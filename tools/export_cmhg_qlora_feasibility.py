"""Export compact QLoRA feasibility evidence without weights or raw text."""

import json

from cmhg_main_common import ROOT, file_hash, read_json


def main():
    data_path = ROOT / "results/cmhg_qlora_readiness_v1.json"
    gpu_path = ROOT / "outputs/cmhg_qlora_feasibility_v1/gpu_gate.json"
    data, gpu = read_json(data_path), read_json(gpu_path)
    for relative, expected in data["input_sha256"].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError(f"Readiness input changed: {relative}")
    if gpu["code_sha256"] != file_hash(ROOT / "tools/probe_cmhg_qlora_gpu.py"):
        raise ValueError("Probe code changed")
    if (gpu["status"] != "short_synthetic_gate_passed; full_length_training_unverified"
            or [s["sequence_length"] for s in gpu["steps"]] != [128, 512]
            or not all(s["finite_nonzero_gradients"] and s["adapter_update_verified"] for s in gpu["steps"])):
        raise ValueError("Probe did not pass the declared short-input checks")
    for language, item in data["languages"].items():
        n = item["counts"]["full_rows"]
        retained = item["counts"]["retained_unique_bodies_after_exact_filters_only"]
        if sum(item["sequential_exclusions"].values()) + retained != n:
            raise ValueError(f"Exclusion accounting mismatch: {language}")
    # Synthetic losses are diagnostic only and are omitted from public evidence.
    public_gpu = {k: v for k, v in gpu.items() if k != "steps"}
    public_gpu["steps"] = [{k: v for k, v in step.items() if k != "loss_diagnostic_only"} for step in gpu["steps"]]
    result = {"report_id": "cmhg_qlora_feasibility_v1", "date_jst": "2026-12-07",
              "scope": "readiness and synthetic backward probe; adaptation quality not evaluated",
              "decision": {"continue_qlora_preparation": True, "start_cmhg_training_now": False,
                           "current_blockers": ["fixed leakage-audited training/validation split absent",
                                                "representative training input-length and memory/throughput gate absent",
                                                "adapter save/reload and matched evaluation route absent"],
                           "hardware_impossibility_proven": False},
              "evidence_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p)
                                  for p in [data_path, gpu_path, ROOT / "tools/export_cmhg_qlora_feasibility.py"]},
              "gpu_probe": public_gpu, "data_audit": data}
    output = ROOT / "results/cmhg_qlora_feasibility_v1.json"
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if output.exists():
        if output.read_text(encoding="utf-8") != payload:
            raise ValueError("Existing feasibility report differs")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    print(json.dumps({"synthetic_steps_verified": 2, "languages_audited": len(data["languages"]),
                      "continue_preparation": True, "start_cmhg_training_now": False}))


if __name__ == "__main__":
    main()
