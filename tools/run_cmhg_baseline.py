"""Run CMHG generation or 4-choice selection baseline with a fixed config.

The script writes JSONL predictions and records clipping/token statistics for
later metrics. It is intended for the fixed evaluation candidates created before
model-output inspection.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def read_csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_article_rows(root, revision, language):
    source = root / "data/raw/cmhg" / revision / language / "average_score_4_or_higher.csv"
    return {row["id"].strip(): row for row in read_csv_rows(source)}


def parse_choice(text):
    stripped = text.strip()
    match = re.search(r"[1-4]", stripped)
    return match.group(0) if match else None


def build_generation_messages(article):
    return [
        {"role": "system", "content": "Write one headline in the same language as the article. Output only the headline."},
        {"role": "user", "content": article},
    ]


def build_selection_messages(article, choices):
    choice_lines = "\n".join(f"{choice['label']}. {choice['title']}" for choice in choices)
    return [
        {"role": "system", "content": "Select the headline that best matches the article. Output only one digit: 1, 2, 3, or 4."},
        {"role": "user", "content": f"Article:\n{article}\n\nCandidate headlines:\n{choice_lines}\n\nAnswer with one digit only."},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["generation", "selection"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--quantization", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--article-token-budget", type=int, default=1800)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--limit-per-language", type=int, default=None)
    parser.add_argument("--languages", default="bo,mn,ug")
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_new_tokens is None:
        args.max_new_tokens = 64 if args.task == "generation" else 8
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; baseline requires local GPU")

    root = Path(__file__).resolve().parents[1]
    eval_spec = json.loads((root / "experiments/cmhg_eval_candidates.json").read_text(encoding="utf-8"))
    selection_spec = None
    if args.task == "selection":
        selection_spec = json.loads((root / "experiments/cmhg_selection_candidates.json").read_text(encoding="utf-8"))
    revision = eval_spec["dataset_revision"]
    languages = [item.strip() for item in args.languages.split(",") if item.strip()]

    model_kwargs = {}
    tokenizer_kwargs = {}
    if args.model_revision:
        model_kwargs["revision"] = args.model_revision
        tokenizer_kwargs["revision"] = args.model_revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    quantization_config = None
    if args.quantization == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    print(json.dumps({"loading_model": args.model, "task": args.task, "quantization": args.quantization}, ensure_ascii=False), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        **model_kwargs,
    )

    if args.output:
        output_path = root / args.output
    else:
        safe_model = args.model.replace("/", "__")
        output_path = root / f"outputs/cmhg_{args.task}_{safe_model}_budget{args.article_token_budget}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and output_path.exists():
        with output_path.open(encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                completed.add((rec["task"], rec["language"], rec["article_id"]))

    with output_path.open("a" if args.resume else "w", encoding="utf-8") as output:
        for language in languages:
            rows_by_id = load_article_rows(root, revision, language)
            if args.task == "generation":
                article_ids = [row["id"] for row in eval_spec["languages"][language]["selected"]]
                task_records = [{"article_id": article_id} for article_id in article_ids]
            else:
                task_records = selection_spec["languages"][language]["records"]
            if args.limit_per_language:
                task_records = task_records[:args.limit_per_language]
            for spec in task_records:
                article_id = spec["article_id"]
                key = (args.task, language, article_id)
                if key in completed:
                    continue
                row = rows_by_id[article_id]
                article = row["content"].strip()
                raw_article_ids = tokenizer.encode(article, add_special_tokens=False)
                clipped_article = tokenizer.decode(raw_article_ids[:args.article_token_budget], skip_special_tokens=True)
                if args.task == "generation":
                    messages = build_generation_messages(clipped_article)
                    correct_label = None
                    choices = None
                else:
                    choices = spec["choices"]
                    correct_label = spec["correct_label"]
                    messages = build_selection_messages(clipped_article, choices)
                model_inputs = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_tensors="pt",
                    return_dict=True,
                ).to(model.device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **model_inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                new_ids = generated[0, model_inputs["input_ids"].shape[1]:]
                prediction = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                parsed_label = parse_choice(prediction) if args.task == "selection" else None
                record = {
                    "task": args.task,
                    "dataset_revision": revision,
                    "model_id": args.model,
                    "model_revision": args.model_revision,
                    "quantization": args.quantization,
                    "language": language,
                    "article_id": article_id,
                    "reference_title": row["title"].strip(),
                    "article_token_budget": args.article_token_budget,
                    "raw_article_tokens": len(raw_article_ids),
                    "clipped": len(raw_article_ids) > args.article_token_budget,
                    "actual_prompt_tokens": int(model_inputs["input_ids"].shape[1]),
                    "max_new_tokens": args.max_new_tokens,
                    "generated_tokens": len(new_ids),
                    "seconds": round(elapsed, 3),
                    "prediction": prediction,
                    "parsed_label": parsed_label,
                    "correct_label": correct_label,
                    "selection_correct": (parsed_label == correct_label) if args.task == "selection" else None,
                    "choices": choices,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                print(json.dumps({k: v for k, v in record.items() if k not in {"prediction", "reference_title", "choices"}}, ensure_ascii=False), flush=True)
    print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
