"""Two synthetic QLoRA optimizer steps; never a CMHG quality experiment.

Requires isolated peft==0.22.0 in .cache/qlora_gate_deps. Base weights are
frozen, adapters are ephemeral, and nothing is saved except diagnostic JSON.
"""

import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, read_json

sys.path.insert(0, str(ROOT / ".cache/qlora_gate_deps"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main():
    output = ROOT / "outputs/cmhg_qlora_feasibility_v1/gpu_gate.json"
    if output.exists():
        raise FileExistsError("Keep previous probe; use a new version for another run")
    output.parent.mkdir(parents=True, exist_ok=True)
    config = read_json(ROOT / "experiments/cmhg_main_v1/protocol.json")
    report = {"probe_id": "cmhg_qlora_feasibility_v1", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "synthetic technical probe only; no CMHG articles, evaluation or saved adapter",
              "python": platform.python_version(), "code_sha256": file_hash(__file__),
              "model_id": config["model_id"], "model_revision": config["model_revision"],
              "settings": {"sequence_lengths": [128, 512], "steps_per_length": 1, "batch_size": 1,
                           "r": 8, "alpha": 16, "dropout": 0.0, "target_modules": "all-linear",
                           "seed": 42, "learning_rate": 0.0001, "optimizer": "torch AdamW",
                           "quantization": "NF4", "double_quant": False, "compute_dtype": "bfloat16",
                           "gradient_checkpointing": True, "use_reentrant": False,
                           "input_rule": "seeded random token IDs in [16,128); labels equal inputs",
                           "attention": "sdpa", "use_cache": False}, "steps": []}
    stage = "imports"
    started = time.perf_counter()
    try:
        import torch
        import peft
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        if peft.__version__ != "0.22.0":
            raise ValueError("Expected isolated peft==0.22.0")
        report["libraries"] = {n: importlib.metadata.version(n) for n in
                               ("torch", "transformers", "accelerate", "bitsandbytes", "peft")}
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        report["gpu"] = torch.cuda.get_device_name(0)
        report["cuda"] = torch.version.cuda
        report["bf16_supported"] = torch.cuda.is_bf16_supported()
        report["initial_free_bytes"], report["total_device_bytes"] = torch.cuda.mem_get_info()
        if report["initial_free_bytes"] < 12 * 1024**3:
            raise RuntimeError("Less than 12 GiB free; probe not started")
        torch.cuda.reset_peak_memory_stats()
        stage = "load_base"
        print("Loading fixed local 14B model for synthetic backward probe", flush=True)
        model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"],
            local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False),
            attn_implementation="sdpa", low_cpu_mem_usage=True)
        report["after_load_allocated_bytes"] = torch.cuda.memory_allocated()
        stage = "prepare_adapter"
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                               target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in name for name, _ in trainable):
            raise ValueError("Unexpected trainable base parameter")
        report["trainable_parameters"] = sum(p.numel() for _, p in trainable)
        report["after_prepare_allocated_bytes"] = torch.cuda.memory_allocated()
        optimizer = torch.optim.AdamW([p for _, p in trainable], lr=0.0001)
        model.train()
        for length in (128, 512):
            stage = f"synthetic_step_{length}"
            print(stage, flush=True)
            torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            tokens = torch.randint(16, 128, (1, length), device="cuda")
            step_start = time.perf_counter()
            loss = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), labels=tokens).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite synthetic loss")
            loss.backward()
            grads = [p.grad for _, p in trainable if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                raise ValueError("Missing or nonfinite adapter gradients")
            if not any(torch.count_nonzero(g).item() for g in grads):
                raise ValueError("All adapter gradients are zero")
            probe_parameter = next(p for _, p in trainable if p.grad is not None and torch.count_nonzero(p.grad).item())
            before = probe_parameter.detach().clone()
            optimizer.step()
            if torch.equal(before, probe_parameter):
                raise ValueError("Optimizer did not update adapter")
            torch.cuda.synchronize()
            report["steps"].append({"sequence_length": length, "loss_diagnostic_only": loss.item(),
                                    "seconds": time.perf_counter()-step_start,
                                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                    "finite_nonzero_gradients": True, "adapter_update_verified": True})
            del loss, tokens, before, grads
        report["status"] = "short_synthetic_gate_passed; full_length_training_unverified"
    except Exception as error:
        report["status"] = "technical_probe_failed"
        report["failure_stage"] = stage
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
    finally:
        report["elapsed_seconds"] = time.perf_counter()-started
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
        print(json.dumps({"status": report["status"], "stage": stage, "steps": len(report["steps"])}, ensure_ascii=True), flush=True)
    return 0 if report["status"].startswith("short_synthetic_gate_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
