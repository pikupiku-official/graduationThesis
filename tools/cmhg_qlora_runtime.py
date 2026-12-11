"""Memory-conscious completion-only loss and fixed-data integrity checks."""

import json

from cmhg_main_common import ROOT, file_hash, read_json


def completion_positions(labels):
    """At position t-1 predict supervised label t; microbatch size is one."""
    import torch
    if labels.ndim != 2 or labels.shape[0] != 1 or labels.shape[1] < 2:
        raise ValueError("Expected one sequence with at least two tokens")
    if labels[0, 0].item() != -100:
        raise ValueError("First token has no preceding prediction position")
    positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("No supervised completion tokens")
    return positions, labels[0, positions+1]


def completion_logits(model, input_ids, labels, attention_mask=None):
    positions, targets = completion_positions(labels)
    output = model(input_ids=input_ids, attention_mask=attention_mask,
                   use_cache=False, logits_to_keep=positions)
    return output.logits, targets


def completion_loss(model, input_ids, labels, attention_mask=None):
    import torch.nn.functional as F
    logits, targets = completion_logits(model, input_ids, labels, attention_mask)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


def load_fixed_training_data():
    directory = ROOT / "experiments/cmhg_qlora_data_v2"
    freeze = read_json(directory / "freeze.json")
    for name, digest in freeze["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError("Frozen dataset metadata changed")
    for name, digest in freeze["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError("Frozen preparation code changed")
    for name, info in freeze["processed_files"].items():
        if file_hash(ROOT / name) != info["sha256"]:
            raise ValueError("Frozen token data changed")
    verification_path = ROOT / "results/cmhg_qlora_data_v2_verification.json"
    verification = read_json(verification_path)
    if verification["freeze_sha256"] != file_hash(directory / "freeze.json") or verification["records_verified"] != 990:
        raise ValueError("Independent data verification does not match this freeze")
    if verification["verifier_sha256"] != file_hash(ROOT / "tools/verify_cmhg_qlora_data.py"):
        raise ValueError("Data verifier code changed")
    rows = [json.loads(line) for line in (ROOT / "data/processed/cmhg_qlora_data_v2/train.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 900 or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected the fixed training partition only")
    for row in rows:
        p = row["prompt_tokens"]
        if (len(row["input_ids"]) != row["sequence_tokens"] or row["sequence_tokens"] > 1024
                or row["labels"] != [-100]*p + row["input_ids"][p:]):
            raise ValueError("Invalid training sequence or mask")
    return rows, freeze
