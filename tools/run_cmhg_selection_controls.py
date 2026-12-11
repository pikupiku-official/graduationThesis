"""Run seven new within-article controls; reuse verified original-order cells."""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, json_hash, read_json, text_hash, write_json
from cmhg_selection_controls import (CONDITIONS, control_messages, prediction_identity, row_key,
                                    summarize_cells, validate_baseline, verify_sources)
from run_cmhg_main import load_inputs, run_lock, validate_prompt_length


def load_new_rows(path, expected, identity, entries):
    rows = {}
    if not path.exists():
        return rows
    by_key = {(e["language"], e["article_id"]): e for e in entries}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                raise ValueError("Incomplete final prediction line; preserve and repair before resume")
            row = json.loads(line)
            key = row_key(row)
            if key not in expected or key in rows or row["run_identity"] != identity:
                raise ValueError("Duplicate, foreign or changed control row")
            entry = by_key[key[:2]]
            _, choices, label, _ = control_messages(entry, row["condition"], row["shift"])
            parsed, candidate = prediction_identity(choices, row["prediction"])
            if row["correct_label"] != label or row["parsed_label"] != parsed or row["selected_candidate_id"] != candidate:
                raise ValueError("Answer/identity mapping mismatch")
            if row["selection_correct"] != (parsed == label):
                raise ValueError("Control correctness mismatch")
            if row["candidate_order"] != [str(c["article_id"]) for c in choices]:
                raise ValueError("Candidate order mismatch")
            rows[key] = row
    return rows


def export_summary(directory, run_dir, config, baseline, new_rows, identity):
    if len(new_rows) != config["expected_new_predictions"]:
        raise ValueError("Controls incomplete; do not summarize partial sample")
    all_rows = list(baseline.values()) + list(new_rows.values())
    boot = config["uncertainty"]
    summary = summarize_cells(all_rows, config["languages"], config["n_per_language"], boot["seed"], boot["resamples"])
    summary.update({"config_id": config["config_id"], "run_identity": identity,
                    "purpose": config["purpose"], "uncertainty": config["uncertainty"],
                    "limitations": config["limitations"], "prediction_sha256": file_hash(run_dir / "predictions.jsonl")})
    path = run_dir / "summary.json"
    if path.exists():
        if read_json(path) != summary:
            raise ValueError("Existing summary differs")
    else:
        write_json(path, summary)
    completion = run_dir / "completion.json"
    if not completion.exists():
        write_json(completion, {"config_id": config["config_id"], "run_identity": identity,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "new_predictions": len(new_rows), "reused_predictions": len(baseline),
            "prediction_sha256": summary["prediction_sha256"]})
    public = ROOT / "results" / (config["config_id"] + "_summary.json")
    if public.exists():
        if read_json(public) != summary:
            raise ValueError("Existing public summary differs")
    else:
        write_json(public, summary)
    print(json.dumps({"complete": True, "new_predictions": len(new_rows), "reused": len(baseline)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_selection_controls_v1")
    parser.add_argument("--run-dir", default="outputs/cmhg_selection_controls_v1")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    directory = ROOT / args.experiment
    config = read_json(directory / "protocol.json")
    freeze = read_json(directory / "freeze.json")
    if file_hash(directory / "protocol.json") != freeze["files"]["protocol.json"]:
        raise ValueError("Control protocol changed")
    sources = verify_sources(config, freeze)
    base = ROOT / config["base_experiment"]
    base_config = read_json(base / "protocol.json")
    entries = load_inputs(base_config, read_json(base / "cohort.json"), read_json(base / "selection.json"), read_json(base / "audit.json"))
    with (ROOT / config["base_run"] / "selection.jsonl").open(encoding="utf-8") as handle:
        baseline = validate_baseline([json.loads(line) for line in handle if line.strip()], entries, config, sources["base_run_identity"])
    expected = {(e["language"], e["article_id"], c, shift) for e in entries for c in CONDITIONS for shift in range(4)
                if not (c == "with_article" and shift == 0)}
    if len(expected) != config["expected_new_predictions"]:
        raise ValueError("Unexpected design size")
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + config["model_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_id"], revision=config["tokenizer_revision"], local_files_only=True)
    model_config = AutoConfig.from_pretrained(config["model_id"], revision=config["model_revision"], local_files_only=True)
    maximum = {c: 0 for c in CONDITIONS}
    for entry in entries:
        for condition in CONDITIONS:
            for shift in range(4):
                if condition == "with_article" and shift == 0:
                    continue
                messages, _, _, _ = control_messages(entry, condition, shift)
                encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True)
                length = validate_prompt_length(encoded, config["max_new_tokens"], model_config.max_position_embeddings)
                maximum[condition] = max(maximum[condition], length)
    preflight = {"new_prompts": len(expected), "max_prompt_tokens": maximum}
    print(json.dumps({"preflight": "passed", **preflight}), flush=True)
    if args.preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run_dir = (ROOT / args.run_dir).resolve()
    run_dir.relative_to((ROOT / "outputs").resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / "run.lock"):
        code = ["tools/run_cmhg_selection_controls.py", "tools/cmhg_selection_controls.py", "tools/cmhg_main_common.py", "tools/run_cmhg_main.py"]
        identity_data = {"config": config, "frozen_protocol_sha256": freeze["files"]["protocol.json"], "sources": sources,
                         "code_sha256": {name: file_hash(ROOT / name) for name in code}}
        identity = json_hash(identity_data)
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path)["run_identity"] != identity:
                raise ValueError("Run code/config changed; use a new run-dir")
        else:
            write_json(manifest_path, {**identity_data, "run_identity": identity,
                "started_at_utc": datetime.now(timezone.utc).isoformat(), "preflight": preflight,
                "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                "python": sys.version, "platform": platform.platform(), "device": torch.cuda.get_device_name(0),
                "cuda": torch.version.cuda,
                "libraries": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "tokenizers")},
                "template": control_messages(entries[0], "without_article", 0)[0][0]})
        path = run_dir / "predictions.jsonl"
        new_rows = load_new_rows(path, expected, identity, entries)
        if len(new_rows) == len(expected):
            if (run_dir / "completion.json").exists() and read_json(run_dir / "completion.json")["prediction_sha256"] != file_hash(path):
                raise ValueError("Completed control predictions changed")
            export_summary(directory, run_dir, config, baseline, new_rows, identity)
            return
        set_seed(config["seed"])
        print("Loading pinned Qwen3-14B 4bit for selection controls", flush=True)
        model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"], local_files_only=True,
            device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
        model.eval()
        generation_config = model.generation_config.to_dict()
        if generation_config != read_json(ROOT / config["base_run"] / "model_generation_config.json"):
            raise ValueError("Generation defaults differ from reused baseline")
        config_path = run_dir / "model_generation_config.json"
        if not config_path.exists():
            write_json(config_path, generation_config)
        elif read_json(config_path) != generation_config:
            raise ValueError("Resumed generation defaults changed")
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            for entry in entries:
                for condition in CONDITIONS:
                    for shift in range(4):
                        key = entry["language"], entry["article_id"], condition, shift
                        if key not in expected or key in new_rows:
                            continue
                        messages, choices, label, body = control_messages(entry, condition, shift)
                        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                            enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.inference_mode():
                            output = model.generate(**encoded, max_new_tokens=config["max_new_tokens"],
                                do_sample=False, pad_token_id=tokenizer.eos_token_id)
                        torch.cuda.synchronize()
                        ids = output[0, encoded["input_ids"].shape[1]:].tolist()
                        prediction = tokenizer.decode(ids, skip_special_tokens=True).strip()
                        parsed, candidate = prediction_identity(choices, prediction)
                        eos = model.generation_config.eos_token_id
                        eos = [eos] if isinstance(eos, int) else (eos or [])
                        row = {"run_identity": identity, "config_id": config["config_id"], "task": "selection",
                            "language": entry["language"], "article_id": entry["article_id"], "condition": condition, "shift": shift,
                            "baseline_reused": False, "seed": config["seed"], "do_sample": False, "enable_thinking": False,
                            "model_id": config["model_id"], "model_revision": config["model_revision"],
                            "normalized_content_sha256": entry["cohort"]["normalized_content_sha256"],
                            "input_body_sha256": text_hash(body), "input_body_tokens": entry["cohort"]["content_tokens"] if body else 0,
                            "actual_prompt_tokens": int(encoded["input_ids"].shape[1]), "max_new_tokens": config["max_new_tokens"],
                            "generated_tokens": len(ids), "stop_reason": "eos" if ids and ids[-1] in eos else "max_new_tokens",
                            "seconds": round(time.perf_counter() - start, 3), "prediction": prediction,
                            "candidate_order": [str(c["article_id"]) for c in choices],
                            "parsed_label": parsed, "selected_candidate_id": candidate, "correct_label": label,
                            "selection_correct": parsed == label,
                            "title_substring_in_body": entry["cohort"]["title_substring_in_body"],
                            "completed_at_utc": datetime.now(timezone.utc).isoformat()}
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        new_rows[key] = row
                        counts = Counter((r["language"], r["article_id"]) for r in new_rows.values())
                        progress = {"run_identity": identity, "completed_new_predictions": len(new_rows),
                            "expected_new_predictions": len(expected), "reused_baseline_predictions": len(baseline),
                            "completed_article_blocks": sum(v == 7 for v in counts.values()), "expected_article_blocks": len(entries),
                            "last_language": entry["language"], "last_article_id": entry["article_id"],
                            "last_condition": condition, "last_shift": shift, "updated_at_utc": row["completed_at_utc"]}
                        temporary = run_dir / "progress.tmp"
                        temporary.write_text(json.dumps(progress) + "\n", encoding="utf-8")
                        temporary.replace(run_dir / "progress.json")
                        print(json.dumps(progress), flush=True)
        del model
        torch.cuda.empty_cache()
        export_summary(directory, run_dir, config, baseline, new_rows, identity)


if __name__ == "__main__":
    main()
