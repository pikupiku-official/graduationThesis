"""Small recorded feasibility run for a candidate CMHG model.

This is for model selection, not performance evaluation. It loads one candidate
model with optional 4-bit quantization and runs a few fixed development articles
while recording VRAM, token lengths, clipping, speed, and output length.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def get_model_sha(model_id, revision):
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id, revision=revision).sha
    except Exception as exc:
        return f"unresolved: {exc!r}"


def cuda_snapshot():
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(0),
        "memory_free_mib": round(free / 1024 / 1024, 1),
        "memory_total_mib": round(total / 1024 / 1024, 1),
        "memory_allocated_mib": round(torch.cuda.memory_allocated() / 1024 / 1024, 1),
        "memory_reserved_mib": round(torch.cuda.memory_reserved() / 1024 / 1024, 1),
    }


def read_dev_rows(root, revision, language, ids):
    source = root / "data/raw/cmhg" / revision / language / "average_score_4_or_higher.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        by_id = {row["id"]: row for row in csv.DictReader(handle)}
    return [by_id[article_id] for article_id in ids]


def read_eval_rows(root, revision, language):
    source = root / "data/raw/cmhg" / revision / language / "average_score_4_or_higher.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        by_id = {row["id"]: row for row in csv.DictReader(handle)}
    spec = json.loads((root / "experiments/cmhg_eval_candidates.json").read_text(encoding="utf-8"))
    selected_ids = [row["id"] for row in spec["languages"][language]["selected"]]
    return [by_id[article_id] for article_id in selected_ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--quantization", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--article-token-budget", type=int, default=1800)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--articles-per-language", type=int, default=1)
    parser.add_argument("--source", choices=["dev", "eval_longest"], default="dev")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    dev = json.loads((root / "experiments/cmhg_dev_ids.json").read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; model feasibility requires the local GPU")

    resolved_sha = get_model_sha(args.model, args.model_revision)
    tokenizer_kwargs = {}
    model_kwargs = {}
    if args.model_revision:
        tokenizer_kwargs["revision"] = args.model_revision
        model_kwargs["revision"] = args.model_revision

    report = {
        "purpose": "model feasibility only; not a performance measurement",
        "dataset_revision": dev["revision"],
        "model_id": args.model,
        "model_revision_arg": args.model_revision,
        "model_resolved_sha": resolved_sha,
        "quantization": args.quantization,
        "article_token_budget": args.article_token_budget,
        "max_new_tokens": args.max_new_tokens,
        "articles_per_language": args.articles_per_language,
        "source": args.source,
        "environment": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_before_load": cuda_snapshot(),
        },
        "records": [],
    }

    print(json.dumps({"loading_tokenizer": args.model, "resolved_sha": resolved_sha}, ensure_ascii=False), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)

    quantization_config = None
    if args.quantization == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    print(json.dumps({"loading_model": args.model, "quantization": args.quantization}, ensure_ascii=False), flush=True)
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        **model_kwargs,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    report["load_seconds"] = round(time.perf_counter() - load_start, 3)
    report["environment"]["cuda_after_load"] = cuda_snapshot()
    print(json.dumps({"loaded_seconds": report["load_seconds"], "cuda": report["environment"]["cuda_after_load"]}, ensure_ascii=False), flush=True)

    for language, ids in dev["languages"].items():
        if args.source == "dev":
            rows = read_dev_rows(root, dev["revision"], language, ids[:args.articles_per_language])
        else:
            candidates = read_eval_rows(root, dev["revision"], language)
            rows = sorted(
                candidates,
                key=lambda row: len(tokenizer.encode(row["content"].strip(), add_special_tokens=False)),
                reverse=True,
            )[:args.articles_per_language]
        for row in rows:
            article = row["content"].strip()
            raw_ids = tokenizer.encode(article, add_special_tokens=False)
            clipped_article = tokenizer.decode(raw_ids[:args.article_token_budget], skip_special_tokens=True)
            messages = [
                {"role": "system", "content": "Write one news headline in the same language as the article. Output only the headline."},
                {"role": "user", "content": clipped_article},
            ]
            model_inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            ).to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **model_inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            new_ids = generated[0, model_inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            record = {
                "language": language,
                "article_id": row["id"],
                "raw_article_tokens": len(raw_ids),
                "article_token_budget": args.article_token_budget,
                "clipped": len(raw_ids) > args.article_token_budget,
                "actual_prompt_tokens": int(model_inputs["input_ids"].shape[1]),
                "generated_tokens": len(new_ids),
                "seconds": round(elapsed, 3),
                "tokens_per_second": round(len(new_ids) / elapsed, 3) if elapsed else None,
                "cuda_after_generate": cuda_snapshot(),
                "prediction_preview": prediction[:200],
            }
            report["records"].append(record)
            print(json.dumps({k: v for k, v in record.items() if k != "prediction_preview"}, ensure_ascii=False), flush=True)

    output = args.output
    if output is None:
        safe_model = args.model.replace("/", "__")
        output = f"results/model_feasibility_{safe_model}.json"
    output_path = root / output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
