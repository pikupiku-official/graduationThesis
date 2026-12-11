"""Run the development-only Chinese translation gate with matched controls.

Never loads a reference headline or choices into a translator prompt. Main
evaluation outputs/code stay untouched. Detailed outputs remain ignored.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from cmhg_main_common import ROOT, file_hash, json_hash, normalize, read_csv, read_json, strict_choice, text_hash, write_json
from cmhg_pivot_common import (CONDITIONS, decimal_numbers, generation_messages, prefix_within_budget,
                               split_lossless, translation_flags, translation_messages)
from run_cmhg_main import messages_for, run_lock, validate_prompt_length


def event_key(row):
    return row["stage"], row["language"], row["article_id"], row.get("chunk_index")


def read_events(path, expected, identity):
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                raise ValueError("Incomplete final event line; preserve and repair before resume")
            row = json.loads(line)
            key = event_key(row)
            if row["run_identity"] != identity or key not in expected or key in result:
                raise ValueError("Duplicate, foreign or changed event")
            result[key] = row
    return result


def hydrate(directory, tokenizer):
    config = read_json(directory / "protocol.json")
    freeze = read_json(directory / "freeze.json")
    for name, digest in freeze["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"Frozen gate changed: {name}")
    if file_hash(ROOT / config["base_experiment"] / "freeze.json") != freeze["base_freeze_sha256"]:
        raise ValueError("Base experiment changed")
    for name, digest in freeze["source_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    cohort = read_json(directory / "cohort.json")
    token_length = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    by_language = {}
    for language in config["languages"]:
        raw_path = ROOT / "data/raw/cmhg" / config["dataset_revision"] / language / "average_score_4_or_higher.csv"
        rows = list(read_csv(raw_path))
        counts = Counter(r["id"].strip() for r in rows)
        raw = {r["id"].strip(): r for r in rows}
        entries = []
        for spec in cohort["languages"][language]["selected"]:
            row = raw[spec["id"]]
            if counts[spec["id"]] != 1 or text_hash(row["content"]) != spec["normalized_content_sha256"]:
                raise ValueError("Development body mismatch")
            if text_hash(row["title"]) != spec["title_sha256"]:
                raise ValueError("Development title mismatch")
            body = row["content"].strip()
            if token_length(body) != spec["content_tokens"]:
                raise ValueError("Source token count mismatch")
            chunks = split_lossless(body, config["translation_chunk_token_budget"], token_length)
            if len(chunks) != len(spec["chunks"]):
                raise ValueError("Chunk count changed")
            import hashlib
            for chunk, expected in zip(chunks, spec["chunks"]):
                if hashlib.sha256(chunk.encode("utf-8")).hexdigest() != expected["sha256"]:
                    raise ValueError("Chunk text changed")
            choices = [{**c, "title": normalize(raw[str(c["article_id"])]["title"])} for c in spec["choices"]]
            correct = [c for c in choices if c["role"] == "correct"]
            if len(correct) != 1 or correct[0]["label"] != spec["correct_label"] or str(correct[0]["article_id"]) != spec["id"]:
                raise ValueError("Answer key mismatch")
            if len({c["title"] for c in choices}) != 4:
                raise ValueError("Duplicate option titles")
            entries.append({"language": language, "article_id": spec["id"], "article": body,
                            "reference_title": row["title"].strip(), "choices": choices,
                            "correct_label": spec["correct_label"], "spec": spec, "chunks": chunks})
        by_language[language] = entries
    # Complete one short article in each language before trying the longest.
    inputs = [by_language[l][i] for i in range(config["n_per_language"]) for l in config["languages"]]
    return config, freeze, inputs


def write_gate_summary(run_dir, config, inputs, events, identity):
    summary = {"config_id": config["config_id"], "purpose": config["purpose"], "run_identity": identity,
               "semantic_translation_quality": "unconfirmed", "ready_for_main": False,
               "promotion": "requires inspection; no automatic promotion", "languages": {},
               "limitations": config["limitations"]}
    for language in config["languages"]:
        selected = [e for e in inputs if e["language"] == language]
        completed = [events[("article_complete", language, e["article_id"], None)] for e in selected]
        chunks = [r for r in events.values() if r["stage"] == "translation_chunk" and r["language"] == language]
        if len(chunks) != sum(len(e["chunks"]) for e in selected):
            raise ValueError("Missing translation chunks")
        diagnostics = {}
        for condition in CONDITIONS:
            for task in ("selection", "generation"):
                stage = condition + ":" + task
                rows = [r for r in events.values() if r["stage"] == stage and r["language"] == language]
                expected = sum(not r["translation_flags"] for r in completed)
                if len(rows) != expected:
                    raise ValueError("Incomplete downstream comparison")
                diagnostics[stage] = {"n": len(rows), "seconds": sum(r["seconds"] for r in rows),
                    "eos_count": sum(r["stop_reason"] == "eos" for r in rows),
                    "invalid_count": sum(r["parsed_label"] is None for r in rows) if task == "selection" else None,
                    "note": "development feasibility only; not final quality evaluation"}
        summary["languages"][language] = {"articles": len(completed), "translation_chunks": len(chunks),
            "articles_with_operational_translation_flags": sum(bool(r["translation_flags"]) for r in completed),
            "translation_flag_counts": dict(Counter(f for r in completed for f in r["translation_flags"])),
            "translation_seconds": sum(r["seconds"] for r in chunks),
            "mean_source_tokens": statistics.mean(r["source_tokens"] for r in completed),
            "mean_translated_tokens": statistics.mean(r["translated_tokens"] for r in completed),
            "articles_with_missing_decimal_number_strings": sum(r["missing_decimal_number_count"] > 0 for r in completed),
            "downstream": diagnostics}
    summary["operational_gate_passed"] = all(v["articles_with_operational_translation_flags"] == 0 for v in summary["languages"].values())
    path = run_dir / "gate_summary.json"
    if path.exists():
        if read_json(path) != summary:
            raise ValueError("Existing gate summary differs")
    else:
        write_json(path, summary)
    completion = run_dir / "completion.json"
    if not completion.exists():
        write_json(completion, {"config_id": config["config_id"], "run_identity": identity,
                               "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                               "article_count": len(inputs), "events_sha256": file_hash(run_dir / "events.jsonl"),
                               "main_evaluation_status": "not started; gate is development only"})
    print(json.dumps({"gate_complete": True, "operational_gate_passed": summary["operational_gate_passed"],
                      "semantic_translation_quality": "unconfirmed", "ready_for_main": False}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="experiments/cmhg_pivot_gate_v1")
    parser.add_argument("--run-dir", default="outputs/cmhg_pivot_gate_v1")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    directory = ROOT / args.experiment
    config = read_json(directory / "protocol.json")
    cache = ROOT / ".cache/huggingface/hub" / ("models--" + config["model_id"].replace("/", "--"))
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_id"], revision=config["tokenizer_revision"], local_files_only=True)
    model_config = AutoConfig.from_pretrained(config["model_id"], revision=config["model_revision"], local_files_only=True)
    config, freeze, inputs = hydrate(directory, tokenizer)
    token_length = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    maximum = 0
    maximum_source_downstream = 0
    expected = set()
    for entry in inputs:
        language, article_id = entry["language"], entry["article_id"]
        for i, chunk in enumerate(entry["chunks"]):
            encoded = tokenizer.apply_chat_template(translation_messages(chunk, language), tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=True)
            length = validate_prompt_length(encoded, config["translation_max_new_tokens"], model_config.max_position_embeddings)
            maximum = max(maximum, length)
            expected.add(("translation_chunk", language, article_id, i))
        for condition in CONDITIONS:
            for task in ("generation", "selection"):
                expected.add((condition + ":" + task, language, article_id, None))
        for task in ("selection", "generation"):
            messages = messages_for("selection", entry["article"], entry["choices"]) if task == "selection" else generation_messages(entry["article"], language)
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True)
            length = validate_prompt_length(encoded, config[task + "_max_new_tokens"], model_config.max_position_embeddings)
            maximum_source_downstream = max(maximum_source_downstream, length)
        expected.add(("article_complete", language, article_id, None))
    chunk_count = sum(len(e["chunks"]) for e in inputs)
    print(json.dumps({"preflight": "passed", "articles": len(inputs), "translation_chunks": chunk_count,
                      "max_translation_prompt_tokens": maximum, "max_source_downstream_prompt_tokens": maximum_source_downstream,
                      "max_downstream_predictions": 6 * len(inputs)}), flush=True)
    if args.preflight_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run_dir = (ROOT / args.run_dir).resolve()
    run_dir.relative_to((ROOT / "outputs").resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / "run.lock"):
        names = ["tools/run_cmhg_pivot_gate.py", "tools/cmhg_pivot_common.py", "tools/cmhg_main_common.py", "tools/run_cmhg_main.py"]
        identity_data = {"config": config, "frozen_files": freeze["files"],
                         "code_sha256": {name: file_hash(ROOT / name) for name in names}}
        identity = json_hash(identity_data)
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path)["run_identity"] != identity:
                raise ValueError("Config or code changed; use a new run-dir")
        else:
            write_json(manifest_path, {**identity_data, "run_identity": identity,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                "python": sys.version, "platform": platform.platform(), "device": torch.cuda.get_device_name(0),
                "cuda": torch.version.cuda,
                "libraries": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "bitsandbytes", "accelerate", "tokenizers")},
                "prompt_templates": {"translation": translation_messages("{source_chunk}", "mn"),
                                     "matched_generation": generation_messages("{article}", "mn"),
                                     "selection": messages_for("selection", "{article}", [{"label": "{label}", "title": "{title}"}])}})
        path = run_dir / "events.jsonl"
        events = read_events(path, expected, identity)
        if all(("article_complete", e["language"], e["article_id"], None) in events for e in inputs):
            if (run_dir / "completion.json").exists() and file_hash(path) != read_json(run_dir / "completion.json")["events_sha256"]:
                raise ValueError("Completed event log changed")
            write_gate_summary(run_dir, config, inputs, events, identity)
            return
        set_seed(config["seed"])
        print("Loading cached Qwen3-14B 4bit for development translation gate", flush=True)
        model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"], local_files_only=True,
            device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
        model.eval()
        model_generation = run_dir / "model_generation_config.json"
        if model_generation.exists():
            if read_json(model_generation) != model.generation_config.to_dict():
                raise ValueError("Generation configuration changed")
        else:
            write_json(model_generation, model.generation_config.to_dict())

        def generate(messages, budget):
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
            length = int(encoded["input_ids"].shape[1])
            if length + budget > model_config.max_position_embeddings:
                raise ValueError("Downstream context exceeded")
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=budget, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            ids = output[0, length:].tolist()
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else (eos or [])
            return {"prediction": tokenizer.decode(ids, skip_special_tokens=True).strip(), "generated_tokens": len(ids),
                    "max_new_tokens": budget, "actual_prompt_tokens": length,
                    "stop_reason": "eos" if ids and ids[-1] in eos else "max_new_tokens",
                    "last_token_id": ids[-1] if ids else None, "seconds": round(time.perf_counter() - start, 3)}

        with path.open("a", encoding="utf-8", newline="\n") as handle:
            def save(row):
                row = {"run_identity": identity, "config_id": config["config_id"], "seed": config["seed"],
                       "do_sample": False, "completed_at_utc": datetime.now(timezone.utc).isoformat(), **row}
                key = event_key(row)
                if key in events or key not in expected:
                    raise ValueError("Duplicate or unexpected event write")
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                events[key] = row
                progress = {"run_identity": identity, "purpose": config["purpose"],
                    "completed_articles": sum(r["stage"] == "article_complete" for r in events.values()),
                    "expected_articles": len(inputs),
                    "translation_chunks": sum(r["stage"] == "translation_chunk" for r in events.values()),
                    "expected_translation_chunks": chunk_count,
                    "downstream_predictions": sum(":" in r["stage"] for r in events.values()),
                    "max_downstream_predictions": 6 * len(inputs),
                    "last_stage": row["stage"], "last_language": row["language"], "last_article_id": row["article_id"],
                    "updated_at_utc": row["completed_at_utc"]}
                temporary = run_dir / "progress.tmp"
                temporary.write_text(json.dumps(progress, ensure_ascii=False) + "\n", encoding="utf-8")
                temporary.replace(run_dir / "progress.json")
                print(json.dumps(progress), flush=True)
                return row

            for entry in inputs:
                language, article_id = entry["language"], entry["article_id"]
                if ("article_complete", language, article_id, None) in events:
                    continue
                translated_chunks = []
                for i, chunk in enumerate(entry["chunks"]):
                    key = ("translation_chunk", language, article_id, i)
                    row = events.get(key)
                    if row is None:
                        result = generate(translation_messages(chunk, language), config["translation_max_new_tokens"])
                        row = save({"stage": "translation_chunk", "language": language, "article_id": article_id,
                                    "chunk_index": i, "chunk_sha256": entry["spec"]["chunks"][i]["sha256"],
                                    "source_tokens": token_length(chunk), **result})
                    translated_chunks.append(row)
                translated = "\n".join(r["prediction"] for r in translated_chunks)
                translated_tokens = token_length(translated)
                flags = translation_flags(translated_chunks, translated, token_length, config["downstream_article_token_budget"])
                source_numbers, target_numbers = decimal_numbers(entry["article"]), decimal_numbers(translated)
                short_source = prefix_within_budget(entry["article"], min(entry["spec"]["content_tokens"], translated_tokens), token_length)
                articles = dict(zip(CONDITIONS, (entry["article"], translated, short_source)))
                if not flags:
                    for condition, article in articles.items():
                        for task in ("selection", "generation"):
                            stage = condition + ":" + task
                            if (stage, language, article_id, None) in events:
                                continue
                            messages = messages_for("selection", article, entry["choices"]) if task == "selection" else generation_messages(article, language)
                            budget = config[task + "_max_new_tokens"]
                            result = generate(messages, budget)
                            parsed = strict_choice(result["prediction"]) if task == "selection" else None
                            save({"stage": stage, "language": language, "article_id": article_id, "task": task,
                                  "condition": condition, "chunk_index": None, "body_tokens": token_length(article),
                                  "source_prefix_character_fraction": len(article) / len(entry["article"]) if condition == CONDITIONS[2] else None,
                                  "reference_title": entry["reference_title"], "parsed_label": parsed,
                                  "correct_label": entry["correct_label"] if task == "selection" else None,
                                  "selection_correct": parsed == entry["correct_label"] if task == "selection" else None, **result})
                save({"stage": "article_complete", "language": language, "article_id": article_id, "chunk_index": None,
                      "source_tokens": entry["spec"]["content_tokens"], "translated_tokens": translated_tokens,
                      "source_characters": len(entry["article"]), "translated_characters": len(translated),
                      "translation_flags": flags, "downstream_status": "skipped_translation_failure" if flags else "complete",
                      "missing_decimal_number_count": sum((source_numbers - target_numbers).values()),
                      "added_decimal_number_count": sum((target_numbers - source_numbers).values()),
                      "source_decimal_number_count": sum(source_numbers.values()),
                      "semantic_translation_quality": "unconfirmed"})
        del model
        torch.cuda.empty_cache()
        write_gate_summary(run_dir, config, inputs, events, identity)


if __name__ == "__main__":
    main()
