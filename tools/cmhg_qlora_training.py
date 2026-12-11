"""Deterministic ordering, immutable checkpoints and a resumable training loop.

Shared by the real runner and CPU continuation tests. A committed checkpoint
is an atomically renamed directory; progress.json is advisory only.
"""

import json
import math
import os
import random
import uuid
from collections import Counter
from pathlib import Path

from cmhg_main_common import file_hash, json_hash, read_json, write_json


def epoch_order(rows, epoch, spec):
    languages = sorted({r["language"] for r in rows})
    groups = {}
    for language in languages:
        group = sorted((r for r in rows if r["language"] == language), key=lambda r: r["id"])
        seed = int(json_hash([spec["seed"], "training_order", epoch, language])[:16], 16)
        random.Random(seed).shuffle(group)
        groups[language] = group
    if len({len(g) for g in groups.values()}) != 1:
        raise ValueError("Language partitions must have equal sizes")
    ordered = [groups[lang][i] for i in range(len(groups[languages[0]])) for lang in languages]
    if len(ordered) != spec["train_examples_per_epoch"] or len(ordered) % spec["gradient_accumulation"]:
        raise ValueError("Order does not fit the fixed epoch/update budget")
    return ordered


def validation_scores(model, rows, loss_fn, languages):
    import torch
    model.eval()
    scores = {lang: [] for lang in languages}
    with torch.no_grad():
        for row in rows:
            value = float(loss_fn(model, row).item())
            if not math.isfinite(value):
                raise ValueError("Nonfinite validation NLL")
            scores[row["language"]].append(value)
    if len({len(v) for v in scores.values()}) != 1 or any(not v for v in scores.values()):
        raise ValueError("Validation must cover equally sized language partitions")
    means = {lang: sum(values)/len(values) for lang, values in scores.items()}
    return {"macro_mean_example_nll": sum(means.values())/len(means),
            "languages": {lang: {"n": len(scores[lang]), "mean_example_nll": means[lang]} for lang in languages}}


def selected_epoch(validations):
    candidates = [(value["macro_mean_example_nll"], int(epoch)) for epoch, value in validations.items() if int(epoch) > 0]
    if not candidates:
        raise ValueError("No adapted checkpoint was evaluated")
    return min(candidates)[1]


def capture_rng(device):
    import torch
    return {"torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
            "python": random.getstate()}


def restore_rng(value, device):
    import torch
    torch.set_rng_state(value["torch_cpu"])
    if value["torch_cuda"] is not None:
        if not str(device).startswith("cuda"):
            raise ValueError("CUDA checkpoint cannot resume on CPU")
        torch.cuda.set_rng_state(value["torch_cuda"], device)
    random.setstate(value["python"])


def scan_checkpoints(run, identity):
    """Validate the manifest chain; verify large artifacts for the latest only."""
    run = Path(run)
    entries, previous = [], None
    for path in sorted((run / "checkpoints").glob("update_[0-9][0-9][0-9][0-9][0-9]")):
        if not path.is_dir():
            continue
        commit = read_json(path / "commit.json")
        state = read_json(path / "state.json")
        if (commit["identity"] != identity or state["identity"] != identity
                or commit["previous_commit_sha256"] != previous
                or int(path.name.split("_")[1]) != state["global_update"]
                or file_hash(path / "state.json") != commit["files"]["state.json"]):
            raise ValueError("Foreign, corrupt or discontinuous checkpoint chain")
        entries.append((path, state, commit))
        previous = file_hash(path / "commit.json")
    if entries:
        path, _, commit = entries[-1]
        for relative, digest in commit["files"].items():
            if file_hash(path / relative) != digest:
                raise ValueError(f"Checkpoint artifact changed: {relative}")
    return entries


def save_checkpoint(run, model, optimizer, state, device, save_model, previous_commit):
    import torch
    run = Path(run)
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    name = f"update_{state['global_update']:05d}"
    final = checkpoints / name
    if final.exists():
        raise FileExistsError("Do not overwrite a committed checkpoint")
    staging = checkpoints / (".pending_" + name + "_" + uuid.uuid4().hex)
    staging.mkdir()
    save_model(model, staging / "adapter")
    torch.save({"optimizer": optimizer.state_dict(), "rng": capture_rng(device)}, staging / "resume.pt")
    write_json(staging / "state.json", state)
    files = {str(p.relative_to(staging)).replace("\\", "/"): file_hash(p) for p in sorted(staging.rglob("*")) if p.is_file()}
    commit = {"identity": state["identity"], "global_update": state["global_update"],
              "previous_commit_sha256": previous_commit, "files": files}
    write_json(staging / "commit.json", commit)
    staging.rename(final)
    return final, file_hash(final / "commit.json")


def resume_optimizer(checkpoint, optimizer, device):
    import torch
    saved = torch.load(Path(checkpoint) / "resume.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"], device)


def train_loop(model, optimizer, train_rows, validation_rows, spec, run, identity, device,
               loss_fn, save_model, state=None, previous_commit=None, checkpoint_every=10,
               stop_after_updates=None, progress=None):
    import torch
    run = Path(run)
    languages = sorted({r["language"] for r in train_rows})
    if state is None:
        state = {"identity": identity, "global_update": 0, "next_epoch": 0, "next_micro_index": 0,
                 "validations": {"0": validation_scores(model, validation_rows, loss_fn, languages)},
                 "updates": [], "order_sha256": {str(e): json_hash([(r["language"], r["id"]) for r in epoch_order(train_rows, e, spec)]) for e in range(spec["epochs"])}}
        _, previous_commit = save_checkpoint(run, model, optimizer, state, device, save_model, None)
        if progress:
            progress(state, True)
    if state["identity"] != identity or state["next_micro_index"] % spec["gradient_accumulation"]:
        raise ValueError("Invalid resume cursor")
    expected_update = state["next_epoch"] * spec["optimizer_updates_per_epoch"] + state["next_micro_index"]//spec["gradient_accumulation"]
    if state["global_update"] != expected_update or len(state["updates"]) != expected_update:
        raise ValueError("Resume update count and next example cursor disagree")
    for epoch in range(state["next_epoch"], spec["epochs"]):
        ordered = epoch_order(train_rows, epoch, spec)
        order_hash = json_hash([(r["language"], r["id"]) for r in ordered])
        if state["order_sha256"][str(epoch)] != order_hash:
            raise ValueError("Training order changed")
        start = state["next_micro_index"] if state["next_epoch"] == epoch else 0
        for offset in range(start, len(ordered), spec["gradient_accumulation"]):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            batch = ordered[offset:offset+spec["gradient_accumulation"]]
            for row in batch:
                loss = loss_fn(model, row)
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite training NLL")
                (loss/spec["gradient_accumulation"]).backward()
                losses.append(float(loss.detach().item()))
                del loss
            parameters = [p for p in model.parameters() if p.requires_grad]
            if not any(p.grad is not None for p in parameters):
                raise ValueError("No adapter gradients")
            norm = torch.nn.utils.clip_grad_norm_(parameters, spec["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["global_update"] += 1
            state["next_epoch"], state["next_micro_index"] = epoch, offset+len(batch)
            state["updates"].append({"update": state["global_update"], "epoch": epoch+1,
                "micro_end": offset+len(batch), "mean_example_nll_diagnostic": sum(losses)/len(losses),
                "grad_norm_before_clip": float(norm.item()),
                "examples": [[r["language"], r["id"]] for r in batch]})
            del parameters, norm
            end_epoch = state["next_micro_index"] == len(ordered)
            if end_epoch:
                state["validations"][str(epoch+1)] = validation_scores(model, validation_rows, loss_fn, languages)
                state["next_epoch"], state["next_micro_index"] = epoch+1, 0
            stopping = stop_after_updates is not None and state["global_update"] >= stop_after_updates
            committed = end_epoch or stopping or state["global_update"] % checkpoint_every == 0
            if committed:
                _, previous_commit = save_checkpoint(run, model, optimizer, state, device, save_model, previous_commit)
            if progress:
                progress(state, committed)
            if stopping:
                return state
    return state
