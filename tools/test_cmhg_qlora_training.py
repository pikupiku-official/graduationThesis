"""Meaningful CPU tests for order, stochastic continuation and commit recovery."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from cmhg_main_common import file_hash
from cmhg_qlora_training import epoch_order, resume_optimizer, scan_checkpoints, selected_epoch, train_loop


def tiny_model():
    return torch.nn.Sequential(torch.nn.Linear(5, 9), torch.nn.Tanh(), torch.nn.Dropout(.4), torch.nn.Linear(9, 3))


def loss_fn(model, row):
    x = torch.tensor([[.1, float(row["id"])/10, -.2, .4, .9]])
    target = torch.tensor([int(row["id"]) % 3])
    return torch.nn.functional.cross_entropy(model(x), target)


def save_model(model, path):
    path.mkdir()
    torch.save(model.state_dict(), path / "model.pt")


def fixture():
    rows = [{"language": lang, "id": str(i)} for lang in ["bo", "mn", "ug"] for i in range(6)]
    valid = [{"language": lang, "id": str(i)} for lang in ["bo", "mn", "ug"] for i in [7, 8]]
    spec = {"seed": 42, "epochs": 2, "train_examples_per_epoch": 18,
            "gradient_accumulation": 6, "optimizer_updates_per_epoch": 3, "max_grad_norm": 1.0}
    return rows, valid, spec


class TrainingTests(unittest.TestCase):
    def test_order_is_balanced_unique_and_epoch_specific(self):
        rows, _, spec = fixture()
        first, second = epoch_order(rows, 0, spec), epoch_order(rows, 1, spec)
        self.assertEqual(first, epoch_order(list(reversed(rows)), 0, spec))
        self.assertNotEqual(first, second)
        self.assertEqual(len({(r["language"], r["id"]) for r in first}), 18)
        for start in range(0, 18, 6):
            self.assertEqual([r["language"] for r in first[start:start+6]], ["bo", "mn", "ug"]*2)

    def test_dropout_optimizer_rng_and_next_position_continue_exactly(self):
        rows, valid, spec = fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.manual_seed(42)
            random.seed(42)
            whole = tiny_model()
            whole_opt = torch.optim.AdamW(whole.parameters(), lr=.001)
            expected = train_loop(whole, whole_opt, rows, valid, spec, root/"whole", "fixed", "cpu", loss_fn, save_model, checkpoint_every=2)
            final_rng = torch.get_rng_state().clone()
            torch.manual_seed(42)
            random.seed(42)
            partial = tiny_model()
            opt = torch.optim.AdamW(partial.parameters(), lr=.001)
            stopped = train_loop(partial, opt, rows, valid, spec, root/"split", "fixed", "cpu", loss_fn, save_model,
                                 checkpoint_every=2, stop_after_updates=1)
            self.assertEqual((stopped["next_epoch"], stopped["next_micro_index"]), (0, 6))
            path, state, _ = scan_checkpoints(root/"split", "fixed")[-1]
            torch.manual_seed(991)
            random.seed(991)
            restored = tiny_model()
            restored.load_state_dict(torch.load(path/"adapter/model.pt", weights_only=True))
            restored_opt = torch.optim.AdamW(restored.parameters(), lr=.001)
            resume_optimizer(path, restored_opt, "cpu")
            actual = train_loop(restored, restored_opt, rows, valid, spec, root/"split", "fixed", "cpu", loss_fn, save_model,
                                state=state, previous_commit=file_hash(path/"commit.json"), checkpoint_every=2)
            self.assertEqual(actual, expected)
            for name, parameter in restored.state_dict().items():
                self.assertTrue(torch.equal(parameter, whole.state_dict()[name]), name)
            self.assertTrue(torch.equal(final_rng, torch.get_rng_state()))
            for index, value in whole_opt.state_dict()["state"].items():
                for name, item in value.items():
                    self.assertTrue(torch.equal(item, restored_opt.state_dict()["state"][index][name]))

    def test_incomplete_staging_is_ignored_but_committed_corruption_fails(self):
        rows, valid, spec = fixture()
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            model = tiny_model()
            opt = torch.optim.AdamW(model.parameters())
            train_loop(model, opt, rows, valid, spec, run, "fixed", "cpu", loss_fn, save_model, stop_after_updates=1)
            pending = run/"checkpoints/.pending_update_00002_interrupted"
            pending.mkdir()
            (pending/"partial").write_text("incomplete")
            path, _, _ = scan_checkpoints(run, "fixed")[-1]
            with (path/"resume.pt").open("ab") as handle:
                handle.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                scan_checkpoints(run, "fixed")

    def test_foreign_identity_and_changed_cursor_are_rejected(self):
        rows, valid, spec = fixture()
        with tempfile.TemporaryDirectory() as folder:
            model = tiny_model()
            opt = torch.optim.AdamW(model.parameters())
            train_loop(model, opt, rows, valid, spec, folder, "fixed", "cpu", loss_fn, save_model, stop_after_updates=1)
            with self.assertRaises(ValueError):
                scan_checkpoints(folder, "other")
            path, state, _ = scan_checkpoints(folder, "fixed")[-1]
            state["next_micro_index"] = 7
            with self.assertRaisesRegex(ValueError, "cursor"):
                train_loop(model, opt, rows, valid, spec, folder, "fixed", "cpu", loss_fn, save_model, state=state)

    def test_selection_excludes_baseline_and_keeps_negative_results(self):
        self.assertEqual(selected_epoch({"0": {"macro_mean_example_nll": 0},
                                        "1": {"macro_mean_example_nll": 2},
                                        "2": {"macro_mean_example_nll": 2}}), 1)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TrainingTests)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        root = Path(__file__).resolve().parents[1]
        output = root/"results/cmhg_qlora_training_tests_v1.json"
        report = {"date_jst": "2026-12-07", "tests_passed": result.testsRun,
                  "scope": "CPU stochastic uninterrupted versus resumed training; not a model quality test or cross-hardware determinism guarantee",
                  "tests_sha256": file_hash(Path(__file__)),
                  "engine_sha256": file_hash(root/"tools/cmhg_qlora_training.py"),
                  "exact_cpu_continuation": True}
        if output.exists() and json.loads(output.read_text(encoding="utf-8")) != report:
            raise ValueError("Existing test record differs")
        if not output.exists():
            output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
