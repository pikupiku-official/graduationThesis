"""Verify the resource/reload records and freeze the planned training design."""

import json
import math
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json


def main():
    directory = ROOT / "experiments/cmhg_qlora_resource_gate_v1"
    run = ROOT / "outputs/cmhg_qlora_resource_gate_v1"
    frozen = read_json(directory / "freeze.json")
    config = read_json(directory / "protocol.json")
    probe, reload = read_json(run / "probe.json"), read_json(run / "reload.json")
    for relative, digest in frozen["code_sha256"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError("Frozen resource code changed")
    if frozen["protocol_sha256"] != file_hash(directory / "protocol.json"):
        raise ValueError("Resource protocol changed")
    if (probe["status"] != "resource_and_save_passed; fresh_reload_pending" or
            reload["status"] != "fresh_adapter_optimizer_rng_and_logits_reload_passed"):
        raise ValueError("Resource or fresh reload did not pass")
    if any(r["freeze_sha256"] != file_hash(directory / "freeze.json") or r["cases"] != frozen["cases"] for r in [probe, reload]):
        raise ValueError("Resource records do not match the freeze")
    if (len(probe["microsteps"]) != 12 or len(probe["optimizer_steps"]) != 2
            or not all(s["finite_nonzero_gradients"] and s["adapter_update_verified"] for s in probe["optimizer_steps"])
            or not all(math.isfinite(s["loss_diagnostic_only"]) for s in probe["microsteps"])):
        raise ValueError("Incomplete or invalid technical updates")
    if reload["adapter_tensor_equality"] != "exact" or reload["optimizer_state_equality"] != "exact" or not reload["rng_restored"]:
        raise ValueError("Checkpoint states differ")
    if len(reload["logits_roundtrip"]) != 6 or not all(r["argmax_equal"] for r in reload["logits_roundtrip"]):
        raise ValueError("Roundtrip logits/argmax verification is incomplete")
    artifacts = {}
    for name, digest in probe["artifacts_sha256"].items():
        path = run / name
        if file_hash(path) != digest:
            raise ValueError("Checkpoint file changed")
        artifacts[name] = {"sha256": digest, "bytes": path.stat().st_size}
    adapter_config = read_json(run / "probe_adapter/adapter_config.json")
    if adapter_config["revision"] != config["model_revision"]:
        raise ValueError("Adapter does not identify the fixed base revision")
    records = probe["microsteps"] + probe["optimizer_steps"]
    result = {"config_id": config["config_id"], "date_jst": "2026-12-07",
        "scope": config["scope"], "status": "declared_six_case_resource_and_fresh_reload_checks_passed",
        "main_training_run_started": False, "quality_evaluated": False,
        "settings": config, "cases": frozen["cases"], "gpu": probe["gpu"],
        "total_device_bytes": probe["total_device_bytes"], "trainable_parameters": probe["trainable_parameters"],
        "maximum_allocated_bytes": max(s["peak_allocated_bytes"] for s in records),
        "maximum_reserved_bytes": max(s["peak_reserved_bytes"] for s in records),
        "allocator_note": "PyTorch accounting, not physical resident VRAM or a guarantee for every training input",
        "microsteps": [{k: v for k, v in s.items() if k != "loss_diagnostic_only"} for s in probe["microsteps"]],
        "optimizer_updates_verified": len(probe["optimizer_steps"]),
        "adapter_tensor_equality": reload["adapter_tensor_equality"], "optimizer_state_equality": reload["optimizer_state_equality"],
        "rng_restored": reload["rng_restored"], "logits_roundtrip": reload["logits_roundtrip"],
        "checkpoint_files": artifacts,
        "evidence_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in
                            [run / "probe.json", run / "reload.json", directory / "freeze.json", ROOT / "tools/export_cmhg_qlora_resource.py"]}}
    output = ROOT / "results/cmhg_qlora_resource_gate_v1.json"
    if output.exists():
        if read_json(output) != result:
            raise ValueError("Existing resource report differs")
    else:
        write_json(output, result)
    training = ROOT / "experiments/cmhg_qlora_train_v1"
    spec = read_json(training / "protocol.json")
    if spec["epochs"] * spec["train_examples_per_epoch"] // spec["gradient_accumulation"] != spec["maximum_optimizer_updates"]:
        raise ValueError("Training update budget is inconsistent")
    for key in ["model_id", "model_revision", "seed", "gradient_accumulation", "learning_rate", "optimizer", "betas",
                "epsilon", "weight_decay", "max_grad_norm", "lora", "quantization", "double_quant", "compute_dtype", "attention"]:
        if spec[key] != config[key]:
            raise ValueError(f"Planned training differs from the tested resource condition: {key}")
    frozen_design = {"config_id": spec["config_id"], "scope": "training design fixed; main-run implementation and execution pending",
        "protocol_sha256": file_hash(training / "protocol.json"),
        "data_freeze_sha256": file_hash(ROOT / "experiments/cmhg_qlora_data_v2/freeze.json"),
        "resource_report_sha256": file_hash(output),
        "implementation_requirement": "record actual training/resume/evaluation source hashes before a main run; never use the probe adapter as initialization"}
    path = training / "freeze.json"
    if path.exists():
        current = read_json(path)
        if {k: v for k, v in current.items() if k != "frozen_at_utc"} != frozen_design:
            raise ValueError("Training design freeze differs")
    else:
        write_json(path, {**frozen_design, "frozen_at_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"gate": "passed", "microsteps": 12, "optimizer_updates": 2,
                      "maximum_allocated_gib": round(result["maximum_allocated_bytes"]/2**30, 4),
                      "planned_main_updates": spec["maximum_optimizer_updates"], "main_training_executed": False}))


if __name__ == "__main__":
    main()
