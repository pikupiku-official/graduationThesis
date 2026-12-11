"""Run the frozen main cohort; save immutable configuration and resumable rows.

All model calls are offline. Predictions, run manifests and detailed metrics live
under ignored outputs/. The model is loaded once for both direct tasks.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from cmhg_main_common import (ROOT, file_hash, json_hash, normalize, read_csv,
                              read_json, strict_choice, text_hash, write_json)


def messages_for(task, article, choices=None):
    if task == "generation":
        return [{"role": "system", "content": "Write one headline in the same language as the article. Output only the headline."},
                {"role": "user", "content": article}]
    choice_lines = "\n".join(f"{c['label']}. {c['title']}" for c in choices)
    return [{"role": "system", "content": "Select the headline that best matches the article. Output only one digit: 1, 2, 3, or 4."},
            {"role": "user", "content": f"Article:\n{article}\n\nCandidate headlines:\n{choice_lines}\n\nAnswer with one digit only."}]


def verify_frozen(directory):
    freeze = read_json(directory / "freeze.json")
    for name, digest in freeze["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"Frozen artifact changed: {name}")
    return freeze


def validate_prompt_length(encoded, max_new_tokens, context_limit):
    # transformers 5 returns a BatchEncoding by default: len(encoded) counts
    # fields, not tokens. Always count the single prompt's input_ids explicitly.
    length = len(encoded["input_ids"])
    if length + max_new_tokens > context_limit:
        raise ValueError("Prompt exceeds model context")
    return length


def load_inputs(config, cohort, selection, audit):
    records = []
    for language in config["languages"]:
        relative = f"{language}/average_score_4_or_higher.csv"
        path = ROOT / "data/raw/cmhg" / config["dataset_revision"] / relative
        if file_hash(path) != audit["source_files"][relative]:
            raise ValueError(f"Source changed: {relative}")
        rows = {}
        duplicates = set()
        for row in read_csv(path):
            article_id = row["id"].strip()
            if article_id in rows:
                duplicates.add(article_id)
            rows[article_id] = row
        selected = cohort["languages"][language]["selected"]
        specs = selection["languages"][language]["records"]
        if [s["id"] for s in selected] != [s["article_id"] for s in specs]:
            raise ValueError("Cohort/selection ordering mismatch")
        if len(selected) != config["n_per_language"]:
            raise ValueError("Unexpected cohort size")
        selected_ids = {s["id"] for s in selected}
        if len(selected_ids) != len(selected):
            raise ValueError("Duplicate selected IDs")
        for entry, spec in zip(selected, specs):
            article_id = entry["id"]
            row = rows[article_id]
            if article_id in duplicates or text_hash(row["content"]) != entry["normalized_content_sha256"]:
                raise ValueError("Selected body mismatch")
            if text_hash(row["title"]) != entry["title_sha256"]:
                raise ValueError("Selected title mismatch")
            if len(spec["choices"]) != 4 or {c["label"] for c in spec["choices"]} != set("1234"):
                raise ValueError("Malformed four-choice spec")
            choices = []
            for choice in spec["choices"]:
                if choice["article_id"] not in selected_ids or choice["article_id"] in duplicates:
                    raise ValueError("Candidate outside audited cohort")
                choices.append({**choice, "title": normalize(rows[choice["article_id"]]["title"])})
            if len({c["title"] for c in choices}) != 4:
                raise ValueError("Duplicate choice titles")
            correct = [c for c in choices if c["role"] == "correct"]
            if len(correct) != 1 or correct[0]["article_id"] != article_id or correct[0]["label"] != spec["correct_label"]:
                raise ValueError("Incorrect answer specification")
            records.append({"language": language, "article_id": article_id,
                            "article": row["content"].strip(), "reference_title": row["title"].strip(),
                            "cohort": entry, "choices": choices, "correct_label": spec["correct_label"]})
    return records


def completed_rows(path, expected, identity):
    completed = set()
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                raise ValueError(f"Incomplete final JSONL line; preserve and repair before resume: {path}")
            row = json.loads(line)
            key = (row["task"], row["language"], row["article_id"])
            if key not in expected or key in completed or row.get("run_identity") != identity:
                raise ValueError("Duplicate, foreign or mismatched resumed prediction")
            completed.add(key)
    return completed


@contextmanager
def run_lock(path):
    # Windows automatically releases the byte-range lock when a process exits.
    import msvcrt
    with path.open("a+b") as handle:
        if handle.seek(0, 2) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_main_v1")
    parser.add_argument("--run-dir", default="outputs/cmhg_main_v1_direct")
    parser.add_argument("--preflight-only", action="store_true", help="Validate all prompts offline; do not load generator")
    args = parser.parse_args()
    directory = ROOT / args.experiment
    freeze = verify_frozen(directory)
    config = read_json(directory / "protocol.json")
    cohort = read_json(directory / "cohort.json")
    selections = read_json(directory / "selection.json")
    audit = read_json(directory / "audit.json")
    tasks = ("selection", "generation")
    inputs = load_inputs(config, cohort, selections, audit)
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + config["model_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_id"], revision=config["tokenizer_revision"], local_files_only=True)
    model_config = AutoConfig.from_pretrained(config["model_id"], revision=config["model_revision"], local_files_only=True)
    prompt_summary = {task: {"max_prompt_tokens": 0, "rows": 0} for task in tasks}
    for entry in inputs:
        body_tokens = len(tokenizer.encode(entry["article"], add_special_tokens=False))
        if body_tokens != entry["cohort"]["content_tokens"] or body_tokens > config["article_token_budget"]:
            raise ValueError("Body token count changed or exceeds frozen budget")
        for task in tasks:
            tokens = tokenizer.apply_chat_template(messages_for(task, entry["article"], entry["choices"]),
                        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)
            length = validate_prompt_length(tokens, config["max_new_tokens"][task], model_config.max_position_embeddings)
            prompt_summary[task]["max_prompt_tokens"] = max(prompt_summary[task]["max_prompt_tokens"], length)
            prompt_summary[task]["rows"] += 1
    print(json.dumps({"preflight": "passed", "prompts": prompt_summary}, ensure_ascii=False), flush=True)
    if args.preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_seed(config["seed"])
    run_dir = (ROOT / args.run_dir).resolve()
    # Prevent accidental publication of raw model output in a tracked location.
    run_dir.relative_to((ROOT / "outputs").resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / "run.lock"):
        code_files = ["tools/run_cmhg_main.py", "tools/cmhg_main_common.py", "tools/evaluate_cmhg_outputs.py", "tools/summarize_cmhg_main.py"]
        identity_data = {"config": config, "frozen_files": freeze["files"],
                         "code_sha256": {name: file_hash(ROOT / name) for name in code_files}}
        identity = json_hash(identity_data)
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path)["run_identity"] != identity:
                raise ValueError("Resume config or code changed; use a different run-dir")
        else:
            import importlib.metadata
            manifest = {**identity_data, "run_identity": identity,
                        "started_at_utc": datetime.now(timezone.utc).isoformat(),
                        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                        "python_version": sys.version, "platform": platform.platform(),
                        "libraries": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "tokenizers")},
                        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                        "preflight": prompt_summary,
                        "prompts": {task: messages_for(task, "{article}", [{"label": "{label}", "title": "{title}"}]) for task in tasks},
                        "selection_parse_rule": config["selection_parse_rule"]}
            write_json(manifest_path, manifest)
        expected = {(task, e["language"], e["article_id"]) for e in inputs for task in tasks}
        completed = set()
        for task in tasks:
            task_expected = {key for key in expected if key[0] == task}
            completed |= completed_rows(run_dir / f"{task}.jsonl", task_expected, identity)
        print(json.dumps({"run_identity": identity, "completed": len(completed), "expected": len(expected)}), flush=True)
        if completed != expected:
            print("Loading fixed Qwen3-14B 4bit model from local cache", flush=True)
            model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"],
                local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16), low_cpu_mem_usage=True)
            model.eval()
            generation_config = model.generation_config.to_dict()
            generation_path = run_dir / "model_generation_config.json"
            if not generation_path.exists():
                write_json(generation_path, generation_config)
            elif read_json(generation_path) != generation_config:
                raise ValueError("Loaded generation configuration changed")
            from contextlib import ExitStack
            with ExitStack() as stack:
                handles = {task: stack.enter_context((run_dir / f"{task}.jsonl").open("a", encoding="utf-8", newline="\n")) for task in tasks}
                for entry in inputs:
                    for task in tasks:
                        key = (task, entry["language"], entry["article_id"])
                        if key in completed:
                            continue
                        model_inputs = tokenizer.apply_chat_template(messages_for(task, entry["article"], entry["choices"]),
                            tokenize=True, add_generation_prompt=True, enable_thinking=False,
                            return_tensors="pt", return_dict=True).to(model.device)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.inference_mode():
                            generated = model.generate(**model_inputs, max_new_tokens=config["max_new_tokens"][task],
                                do_sample=False, pad_token_id=tokenizer.eos_token_id)
                        torch.cuda.synchronize()
                        new_ids = generated[0, model_inputs["input_ids"].shape[1]:]
                        token_ids = new_ids.tolist()
                        eos = model.generation_config.eos_token_id
                        eos_ids = [eos] if isinstance(eos, int) else (eos or [])
                        stop_reason = "eos" if token_ids and token_ids[-1] in eos_ids else "max_new_tokens"
                        prediction = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                        parsed = strict_choice(prediction) if task == "selection" else None
                        record = {"run_identity": identity, "config_id": config["config_id"], "task": task,
                                  "condition": config["condition"], "language": entry["language"], "article_id": entry["article_id"],
                                  "dataset_revision": config["dataset_revision"], "model_id": config["model_id"],
                                  "model_revision": config["model_revision"], "seed": config["seed"], "do_sample": False,
                                  "enable_thinking": False, "quantization": config["quantization"],
                                  "normalized_content_sha256": entry["cohort"]["normalized_content_sha256"],
                                  "reference_title": entry["reference_title"], "prediction": prediction,
                                  "article_token_budget": config["article_token_budget"],
                                  "raw_article_tokens": entry["cohort"]["content_tokens"], "clipped": False,
                                  "actual_prompt_tokens": int(model_inputs["input_ids"].shape[1]),
                                  "max_new_tokens": config["max_new_tokens"][task], "generated_tokens": len(token_ids),
                                  "last_token_id": token_ids[-1] if token_ids else None, "stop_reason": stop_reason,
                                  "seconds": round(time.perf_counter() - start, 3),
                                  "parsed_label": parsed, "correct_label": entry["correct_label"] if task == "selection" else None,
                                  "selection_correct": parsed == entry["correct_label"] if task == "selection" else None,
                                  "title_substring_in_body": entry["cohort"]["title_substring_in_body"],
                                  "choices": entry["choices"] if task == "selection" else None,
                                  "completed_at_utc": datetime.now(timezone.utc).isoformat()}
                        handles[task].write(json.dumps(record, ensure_ascii=False) + "\n")
                        handles[task].flush()
                        os.fsync(handles[task].fileno())
                        completed.add(key)
                        progress = {"run_identity": identity, "completed": len(completed), "expected": len(expected),
                                    "last_task": task, "last_language": entry["language"], "last_article_id": entry["article_id"],
                                    "updated_at_utc": record["completed_at_utc"]}
                        progress_path = run_dir / "progress.json"
                        temporary = run_dir / "progress.tmp"
                        temporary.write_text(json.dumps(progress, ensure_ascii=False) + "\n", encoding="utf-8")
                        temporary.replace(progress_path)
                        print(json.dumps({"completed": len(completed), "expected": len(expected),
                                          "task": task, "language": entry["language"], "article_id": entry["article_id"],
                                          "seconds": record["seconds"], "stop_reason": stop_reason}), flush=True)
            del model
            torch.cuda.empty_cache()
        from summarize_cmhg_main import summarize
        summarize(directory, run_dir)


if __name__ == "__main__":
    main()
