"""Run the fixed two-epoch CMHG adaptation with committed-boundary resume.

The design and dataset are immutable. Probe adapters are never loaded. This
runner does not evaluate main-set generation/selection or change old outputs.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, json_hash, read_json, write_json
from cmhg_qlora_runtime import completion_loss, load_fixed_training_data
from cmhg_qlora_training import epoch_order, resume_optimizer, scan_checkpoints, selected_epoch, train_loop
from run_cmhg_main import run_lock

DIRECTORY = ROOT / "experiments/cmhg_qlora_train_v1"
RUN = ROOT / "outputs/cmhg_qlora_train_v1"
CHECKPOINT_EVERY = 10


def preflight():
    spec = read_json(DIRECTORY / "protocol.json")
    design = read_json(DIRECTORY / "freeze.json")
    if file_hash(DIRECTORY / "protocol.json") != design["protocol_sha256"]:
        raise ValueError("Training protocol changed")
    if file_hash(ROOT / "experiments/cmhg_qlora_data_v2/freeze.json") != design["data_freeze_sha256"]:
        raise ValueError("Dataset freeze changed")
    resource_path = ROOT / "results/cmhg_qlora_resource_gate_v1.json"
    if file_hash(resource_path) != design["resource_report_sha256"]:
        raise ValueError("Required resource evidence changed")
    resource = read_json(resource_path)
    if resource["status"] != "declared_six_case_resource_and_fresh_reload_checks_passed":
        raise ValueError("Resource/reload gate has not passed")
    test_path = ROOT / "results/cmhg_qlora_training_tests_v1.json"
    test = read_json(test_path)
    if (not test["exact_cpu_continuation"] or test["tests_passed"] != 5
            or file_hash(ROOT / "tools/test_cmhg_qlora_training.py") != test["tests_sha256"]
            or file_hash(ROOT / "tools/cmhg_qlora_training.py") != test["engine_sha256"]):
        raise ValueError("Continuation tests do not match current code")
    train, data_freeze = load_fixed_training_data()
    validation = [json.loads(s) for s in (ROOT / "data/processed/cmhg_qlora_data_v2/validation.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(validation) != spec["validation_examples"] or any(r["split"] != "validation" for r in validation):
        raise ValueError("Invalid validation partition")
    if {r["normalized_content_sha256"] for r in train} & {r["normalized_content_sha256"] for r in validation}:
        raise ValueError("Training/validation body overlap")
    orders = {str(e): json_hash([(r["language"], r["id"]) for r in epoch_order(train, e, spec)]) for e in range(spec["epochs"])}
    names = ["run_cmhg_qlora_train.py", "cmhg_qlora_training.py", "test_cmhg_qlora_training.py",
             "cmhg_qlora_runtime.py", "probe_cmhg_qlora_resource.py", "cmhg_main_common.py", "run_cmhg_main.py"]
    implementation = {"config_id": spec["config_id"], "design_freeze_sha256": file_hash(DIRECTORY / "freeze.json"),
        "test_evidence_sha256": file_hash(test_path), "checkpoint_every_optimizer_updates": CHECKPOINT_EVERY,
        "checkpoint_rule": "every ten updates and each validated epoch boundary; save only after complete accumulation windows",
        "retention": "keep every committed checkpoint and unfinished staging directory; no pruning",
        "rng": "torch CPU/CUDA and Python global; sampler uses separate deterministic language/epoch RNGs",
        "order_sha256": orders,
        "code_sha256": {"tools/"+name: file_hash(ROOT / "tools" / name) for name in names}}
    path = DIRECTORY / "implementation_freeze.json"
    if path.exists():
        if read_json(path) != implementation:
            raise ValueError("Training implementation changed; preserve the run and create a new implementation ID")
    else:
        write_json(path, implementation)
    runtime = {**spec, "dependencies": resource["settings"]["dependencies"]}
    return runtime, train, validation, json_hash(implementation)


def advisory_progress(value):
    path = RUN / "progress.json"
    temporary = RUN / f"progress_{os.getpid()}.tmp"
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.05*(attempt+1))
    except OSError as error:
        print(json.dumps({"advisory_progress_write_failed": type(error).__name__,
                          "committed_update": value.get("committed_optimizer_updates")}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--stop-after-updates", type=int, help="Gracefully save and stop at an optimizer boundary")
    args = parser.parse_args()
    spec, train, validation, identity = preflight()
    if args.preflight_only:
        print(json.dumps({"preflight": "passed", "identity": identity, "train": len(train), "validation": len(validation),
                          "epochs": spec["epochs"], "maximum_updates": spec["maximum_optimizer_updates"]}), flush=True)
        return 0
    RUN.mkdir(parents=True, exist_ok=True)
    with run_lock(RUN / "run.lock"):
        entries = scan_checkpoints(RUN, identity)
        if (RUN / "completion.json").exists():
            complete = read_json(RUN / "completion.json")
            if complete["identity"] != identity or not entries or entries[-1][1]["global_update"] != spec["maximum_optimizer_updates"]:
                raise ValueError("Completion and latest checkpoint disagree")
            selected = RUN / complete["selected_checkpoint"]
            commit = read_json(selected / "commit.json")
            for name, digest in commit["files"].items():
                if file_hash(selected / name) != digest:
                    raise ValueError("Selected checkpoint changed")
            print(json.dumps({"already_complete": True, "updates": spec["maximum_optimizer_updates"]}), flush=True)
            return 0
        sys.path.insert(0, str(ROOT / ".cache/qlora_gate_deps"))
        from probe_cmhg_qlora_resource import imports, inputs_for, load_base, optimizer_for
        torch, peft, _, _ = imports(spec)
        free, total = torch.cuda.mem_get_info()
        if free < 12*1024**3 or shutil.disk_usage(RUN).free < 25*1024**3:
            raise RuntimeError("Need at least 12 GiB free GPU and 25 GiB free disk before starting")
        random.seed(spec["seed"])
        manifest = {"identity": identity, "config_id": spec["config_id"],
            "implementation_freeze_sha256": file_hash(DIRECTORY / "implementation_freeze.json"),
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "dependencies": spec["dependencies"], "settings": spec,
            "initialization": "fresh original base/new adapter or validated main-run checkpoint only; no technical probe adapter"}
        manifest_path = RUN / "run_manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path) != manifest:
                raise ValueError("Run manifest or environment differs")
        else:
            write_json(manifest_path, manifest)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt_path = RUN / ("attempt_" + stamp + ".json")
        write_json(attempt_path, {"identity": identity, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                                "pid": os.getpid(), "resume_update": entries[-1][1]["global_update"] if entries else 0})
        last_committed = entries[-1][1]["global_update"] if entries else 0
        started = time.perf_counter()
        advisory_progress({"status": "loading_model", "identity": identity, "pid": os.getpid(),
                           "committed_optimizer_updates": last_committed, "maximum_optimizer_updates": spec["maximum_optimizer_updates"]})
        try:
            base = load_base(spec, True)
            if entries:
                checkpoint, state, _ = entries[-1]
                model = peft.PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True, strict_adapter_check="error")
                previous_commit = file_hash(checkpoint / "commit.json")
            else:
                lc = spec["lora"]
                model = peft.get_peft_model(base, peft.LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                    target_modules=lc["target_modules"], bias=lc["bias"], task_type="CAUSAL_LM", revision=spec["model_revision"]))
                state, previous_commit = None, None
            optimizer = optimizer_for(model, spec)
            if entries:
                resume_optimizer(checkpoint, optimizer, "cuda:0")
            advisory_progress({"status": "baseline_validation" if state is None else "resumed",
                "identity": identity, "pid": os.getpid(), "committed_optimizer_updates": last_committed,
                "maximum_optimizer_updates": spec["maximum_optimizer_updates"]})

            def loss_fn(module, row):
                tokens, labels, mask = inputs_for(row)
                return completion_loss(module, tokens, labels, mask)

            def save_model(module, path):
                module.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)

            def progress(value, committed):
                nonlocal last_committed
                if committed:
                    last_committed = value["global_update"]
                info = {"status": "running", "identity": identity, "pid": os.getpid(),
                    "observed_optimizer_updates": value["global_update"], "committed_optimizer_updates": last_committed,
                    "maximum_optimizer_updates": spec["maximum_optimizer_updates"],
                    "next_epoch": value["next_epoch"], "next_micro_index": value["next_micro_index"],
                    "validation_epochs_complete": sorted(map(int, value["validations"])),
                    "elapsed_attempt_seconds": time.perf_counter()-started,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat()}
                advisory_progress(info)
                print(json.dumps(info), flush=True)

            state = train_loop(model, optimizer, train, validation, spec, RUN, identity, "cuda:0", loss_fn, save_model,
                state=state, previous_commit=previous_commit, checkpoint_every=CHECKPOINT_EVERY,
                stop_after_updates=args.stop_after_updates, progress=progress)
            if state["global_update"] == spec["maximum_optimizer_updates"] and state["next_epoch"] == spec["epochs"]:
                epoch = selected_epoch(state["validations"])
                selected = RUN / "checkpoints" / f"update_{epoch*spec['optimizer_updates_per_epoch']:05d}"
                commit = read_json(selected / "commit.json")
                for name, digest in commit["files"].items():
                    if file_hash(selected / name) != digest:
                        raise ValueError("Selected checkpoint artifact changed")
                completion = {"identity": identity, "config_id": spec["config_id"],
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(), "optimizer_updates": state["global_update"],
                    "epochs": state["next_epoch"], "validation": state["validations"], "selected_epoch": epoch,
                    "selected_checkpoint": str(selected.relative_to(RUN)).replace("\\", "/"),
                    "selected_commit_sha256": file_hash(selected / "commit.json"),
                    "main_evaluation_status": "not executed; training validation is not headline quality evaluation"}
                write_json(RUN / "completion.json", completion)
                advisory_progress({"status": "training_complete", "optimizer_updates": state["global_update"], "selected_epoch": epoch})
                print(json.dumps({"training_complete": True, "updates": state["global_update"], "selected_epoch": epoch}), flush=True)
            else:
                advisory_progress({"status": "gracefully_stopped", "committed_optimizer_updates": last_committed,
                                   "identity": identity, "updated_at_utc": datetime.now(timezone.utc).isoformat()})
        except BaseException as error:
            failure = {"identity": identity, "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(error).__name__, "error": str(error), "last_committed_optimizer_updates": last_committed,
                "policy": "preserve failure/staging; replay from last committed checkpoint; no parameter/length changes"}
            write_json(RUN / ("failure_" + stamp + ".json"), failure)
            advisory_progress({**failure, "status": "failed"})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
