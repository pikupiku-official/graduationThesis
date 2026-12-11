"""Technical 1024-token resource gate and fresh-process adapter/optimizer reload.

Only six fixed training cases are used. Probe adapters and diagnostic outputs
stay under ignored outputs/ and must never initialize a main adaptation run.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, read_json, write_json
from cmhg_qlora_runtime import completion_loss, completion_positions, load_fixed_training_data

DIRECTORY = ROOT / "experiments/cmhg_qlora_resource_gate_v1"
RUN = ROOT / "outputs/cmhg_qlora_resource_gate_v1"
sys.path.insert(0, str(ROOT / ".cache/qlora_gate_deps"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def cases_for(rows, config):
    cases = []
    for metric in ["sequence_tokens", "target_tokens"]:
        for language in config["languages"]:
            row = min((r for r in rows if r["language"] == language),
                      key=lambda r: (-r[metric], -r["sequence_tokens"], r["id"]))
            cases.append(row)
    if len({(r["language"], r["id"]) for r in cases}) != 6:
        raise ValueError("Expected six distinct fixed stress examples")
    return cases


def preflight():
    config = read_json(DIRECTORY / "protocol.json")
    rows, _ = load_fixed_training_data()
    cases = cases_for(rows, config)
    code = [ROOT / "tools" / n for n in ["probe_cmhg_qlora_resource.py", "cmhg_qlora_runtime.py", "test_cmhg_qlora_runtime.py", "cmhg_main_common.py"]]
    frozen = {"config_id": config["config_id"], "code_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in code},
        "protocol_sha256": file_hash(DIRECTORY / "protocol.json"),
        "data_freeze_sha256": file_hash(ROOT / "experiments/cmhg_qlora_data_v2/freeze.json"),
        "verification_sha256": file_hash(ROOT / "results/cmhg_qlora_data_v2_verification.json"),
        "cases": [{k: r[k] for k in ["language", "id", "sequence_tokens", "prompt_tokens", "target_tokens"]} for r in cases]}
    path = DIRECTORY / "freeze.json"
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError("Resource gate configuration changed")
    else:
        write_json(path, frozen)
    return config, cases, frozen


def imports(config):
    import torch
    import peft
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    for name, version in config["dependencies"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Dependency differs: {name}")
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch, peft, AutoModelForCausalLM, BitsAndBytesConfig


def load_base(config, gradient_checkpointing):
    torch, peft, AutoModel, BNB = imports(config)
    model = AutoModel.from_pretrained(config["model_id"], revision=config["model_revision"],
        local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        quantization_config=BNB(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False),
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    model.config.use_cache = False
    model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None)
    return model


def optimizer_for(model, config):
    import torch
    parameters = [p for n, p in model.named_parameters() if p.requires_grad]
    if not parameters or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise ValueError("Unexpected trainable base weights")
    return torch.optim.AdamW(parameters, lr=config["learning_rate"], betas=tuple(config["betas"]),
        eps=config["epsilon"], weight_decay=config["weight_decay"])


def inputs_for(row):
    import torch
    tokens = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
    labels = torch.tensor([row["labels"]], dtype=torch.long, device="cuda")
    return tokens, labels, torch.ones_like(tokens)


def state_digest(state):
    import torch
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update((name + str(tensor.dtype) + str(tuple(tensor.shape))).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def sampled_logits(model, row):
    import torch
    tokens, labels, mask = inputs_for(row)
    positions, _ = completion_positions(labels)
    positions = torch.unique(torch.cat([positions[:8], positions[-1:]]), sorted=True)
    with torch.no_grad():
        logits = model(input_ids=tokens, attention_mask=mask, use_cache=False, logits_to_keep=positions).logits
    if not torch.isfinite(logits).all().item():
        raise ValueError("Nonfinite roundtrip logits")
    return logits.detach().cpu().contiguous(), positions.tolist()


def probe(config, cases, report):
    torch, peft, _, _ = imports(config)
    from safetensors.torch import save_file
    report["initial_free_bytes"], report["total_device_bytes"] = torch.cuda.mem_get_info()
    report["gpu"] = torch.cuda.get_device_name(0)
    if report["initial_free_bytes"] < 12*1024**3:
        raise RuntimeError("Less than 12 GiB free; model was not loaded")
    report["stage"] = "load_and_prepare"
    print(report["stage"], flush=True)
    model = load_base(config, True)
    lc = config["lora"]
    model = peft.get_peft_model(model, peft.LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], bias=lc["bias"], task_type="CAUSAL_LM", revision=config["model_revision"]))
    report["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["after_prepare_allocated_bytes"] = torch.cuda.memory_allocated()
    optimizer = optimizer_for(model, config)
    report["microsteps"] = []
    model.train()
    for update in range(config["optimizer_updates"]):
        optimizer.zero_grad(set_to_none=True)
        report["stage"] = f"optimizer_window_{update+1}"
        for row in cases:
            tokens, labels, mask = inputs_for(row)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            loss = completion_loss(model, tokens, labels, mask)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite diagnostic loss")
            (loss/config["gradient_accumulation"]).backward()
            torch.cuda.synchronize()
            item = {"update_window": update+1, "language": row["language"], "id": row["id"],
                "sequence_tokens": row["sequence_tokens"], "target_tokens": row["target_tokens"],
                "seconds": time.perf_counter()-started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "loss_diagnostic_only": loss.item()}
            report["microsteps"].append(item)
            print(json.dumps({k: v for k, v in item.items() if k != "loss_diagnostic_only"}), flush=True)
            del loss, tokens, labels, mask
        parameters = [p for p in model.parameters() if p.requires_grad]
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
            raise ValueError("Missing, zero or nonfinite gradients")
        norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
        parameter = next(p for p in parameters if p.grad is not None and torch.count_nonzero(p.grad).item())
        before = parameter.detach().clone()
        optimizer.step()
        if torch.equal(parameter, before):
            raise ValueError("No adapter update")
        report.setdefault("optimizer_steps", []).append({"update": update+1, "finite_nonzero_gradients": True,
            "adapter_update_verified": True, "gradient_norm_before_clip": norm.item(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        del grads, before, parameters, parameter, norm
    report["stage"] = "save_checkpoint"
    adapter = RUN / "probe_adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    report["adapter_state_sha256"] = state_digest(peft.get_peft_model_state_dict(model))
    torch.save({"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "optimizer_updates": config["optimizer_updates"]}, RUN / "optimizer_rng.pt")
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    model.eval()
    references, positions = {}, {}
    for row in cases:
        name = row["language"] + "_" + row["id"]
        references[name], positions[name] = sampled_logits(model, row)
    save_file(references, str(RUN / "roundtrip_logits.safetensors"))
    report["sampled_logit_positions"] = positions
    paths = [*sorted(adapter.glob("*")), RUN / "optimizer_rng.pt", RUN / "roundtrip_logits.safetensors"]
    report["artifacts_sha256"] = {str(p.relative_to(RUN)).replace("\\", "/"): file_hash(p) for p in paths if p.is_file()}
    report["status"] = "resource_and_save_passed; fresh_reload_pending"


def reload(config, cases, report):
    torch, peft, _, _ = imports(config)
    from safetensors.torch import load_file
    original = read_json(RUN / "probe.json")
    if original["status"] != "resource_and_save_passed; fresh_reload_pending":
        raise ValueError("Probe did not finish")
    for name, digest in original["artifacts_sha256"].items():
        if file_hash(RUN / name) != digest:
            raise ValueError("Saved checkpoint artifact changed")
    report["stage"] = "fresh_base_and_adapter_load"
    print(report["stage"], flush=True)
    base = load_base(config, False)
    model = peft.PeftModel.from_pretrained(base, RUN / "probe_adapter", is_trainable=True, strict_adapter_check="error")
    digest = state_digest(peft.get_peft_model_state_dict(model))
    if digest != original["adapter_state_sha256"]:
        raise ValueError("Adapter tensor state differs after fresh load")
    report["adapter_tensor_equality"] = "exact"
    checkpoint = torch.load(RUN / "optimizer_rng.pt", map_location="cpu", weights_only=True)
    optimizer = optimizer_for(model, config)
    optimizer.load_state_dict(checkpoint["optimizer"])
    restored = optimizer.state_dict()
    if restored["param_groups"] != checkpoint["optimizer"]["param_groups"] or restored["state"].keys() != checkpoint["optimizer"]["state"].keys():
        raise ValueError("Optimizer parameter groups differ")
    for index, state in checkpoint["optimizer"]["state"].items():
        for name, value in state.items():
            current = restored["state"][index][name]
            if isinstance(value, torch.Tensor):
                if not torch.equal(value, current.cpu()):
                    raise ValueError("Optimizer tensor differs")
            elif value != current:
                raise ValueError("Optimizer state differs")
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])
    report["optimizer_state_equality"] = "exact"
    report["rng_restored"] = torch.equal(torch.get_rng_state(), checkpoint["cpu_rng"]) and torch.equal(torch.cuda.get_rng_state(), checkpoint["cuda_rng"])
    if not report["rng_restored"]:
        raise ValueError("RNG state differs")
    del optimizer, restored, checkpoint
    model.eval()
    references = load_file(str(RUN / "roundtrip_logits.safetensors"), device="cpu")
    report["logits_roundtrip"] = []
    for row in cases:
        name = row["language"] + "_" + row["id"]
        actual, positions = sampled_logits(model, row)
        expected = references[name]
        if positions != original["sampled_logit_positions"][name]:
            raise ValueError("Roundtrip positions changed")
        difference = (actual-expected).abs().max().item()
        if not torch.allclose(actual, expected, atol=config["roundtrip"]["logits_atol"], rtol=config["roundtrip"]["logits_rtol"]):
            raise ValueError(f"Roundtrip logits differ for {name}: {difference}")
        report["logits_roundtrip"].append({"language": row["language"], "id": row["id"],
            "prediction_positions": len(positions), "vocabulary_size": actual.shape[-1], "max_absolute_difference": difference,
            "argmax_equal": torch.equal(actual.argmax(-1), expected.argmax(-1))})
    report["status"] = "fresh_adapter_optimizer_rng_and_logits_reload_passed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["preflight", "probe", "reload"], required=True)
    phase = parser.parse_args().phase
    config, cases, frozen = preflight()
    if phase == "preflight":
        print(json.dumps({"preflight": "passed", "cases": frozen["cases"]}), flush=True)
        return 0
    output = RUN / (phase + ".json")
    if output.exists() or phase == "probe" and (RUN / "probe_adapter").exists():
        raise FileExistsError("Keep previous gate artifacts; use a new gate ID")
    RUN.mkdir(parents=True, exist_ok=True)
    report = {"config_id": config["config_id"], "phase": phase, "scope": config["scope"],
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "freeze_sha256": file_hash(DIRECTORY / "freeze.json"), "settings": config, "cases": frozen["cases"], "stage": "imports"}
    started = time.perf_counter()
    try:
        {"probe": probe, "reload": reload}[phase](config, cases, report)
    except Exception as error:
        report.update(status="technical_gate_failed", error_type=type(error).__name__, error=str(error))
    finally:
        report["elapsed_seconds"] = time.perf_counter()-started
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output, report)
        print(json.dumps({"phase": phase, "status": report["status"], "stage": report["stage"]}), flush=True)
    return 1 if report["status"] == "technical_gate_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
