"""Pure rules for bounded QLoRA data preparation; no model loading."""

import re

from cmhg_main_common import Components, json_hash, normalize, text_hash
from run_cmhg_main import messages_for


def title_in_body(body, title):
    body, title = normalize(body), normalize(title)
    compact_body, compact_title = re.sub(r"\s+", "", body), re.sub(r"\s+", "", title)
    return bool(title) and (title in body or bool(compact_title) and compact_title in compact_body)


def encode_supervision(tokenizer, body, title):
    """Exactly preserve the direct-generation prompt and supervise target/EOS only."""
    encoded = tokenizer.apply_chat_template(messages_for("generation", body.strip()),
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    prompt = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
    target = list(tokenizer.encode(title.strip(), add_special_tokens=False))
    if tokenizer.eos_token_id is None or not prompt or not target:
        raise ValueError("Missing prompt, target or EOS")
    input_ids = prompt + target + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt) + target + [tokenizer.eos_token_id]
    return {"input_ids": input_ids, "labels": labels,
            "prompt_tokens": len(prompt), "target_tokens": len(target), "sequence_tokens": len(input_ids)}


def select_components(nodes, near_edges, spec):
    """Reject protected connected components; keep one row/component globally."""
    components = Components(len(nodes))
    owners = {}
    exact_edges = {"body": 0, "title": 0, "url": 0}
    for index, node in enumerate(nodes):
        keys = [("body", node["normalized_content_sha256"])]
        keys += [("title", t) for t in node.get("title_hashes", [node.get("title_sha256")]) if t]
        keys += [("url", u) for u in node["url_hashes"]]
        for kind, value in keys:
            key = kind, value
            if key in owners:
                components.join(index, owners[key])
                exact_edges[kind] += 1
            else:
                owners[key] = index
    near_count, boundary_count = 0, 0
    for a, b, similarity in near_edges:
        components.join(a, b)
        near_count += 1
        boundary_count += int(nodes[a]["protected"] != nodes[b]["protected"])
    protected_roots = {components.find(i) for i, n in enumerate(nodes) if n["protected"]}
    members = {}
    for i, node in enumerate(nodes):
        members.setdefault(components.find(i), []).append(node["normalized_content_sha256"])
    candidates = sorted(((i, n) for i, n in enumerate(nodes) if not n["protected"]),
                        key=lambda item: (item[1]["rank"], item[1]["language"], item[1]["id"]))
    selected, used, counts = [], set(), {lang: 0 for lang in spec["languages"]}
    rejected_protected = {lang: 0 for lang in spec["languages"]}
    target = spec["train_per_language"] + spec["validation_per_language"]
    for index, node in candidates:
        root = components.find(index)
        language = node["language"]
        if root in protected_roots:
            rejected_protected[language] += 1
            continue
        if root in used or counts[language] == target:
            continue
        selected.append({**node, "component_sha256": json_hash(sorted(set(members[root])))})
        used.add(root)
        counts[language] += 1
    if any(n != target for n in counts.values()):
        raise ValueError(f"Insufficient audited components: {counts}; need {target} per language")
    for language in spec["languages"]:
        rows = sorted((n for n in selected if n["language"] == language), key=lambda n:
                      json_hash([spec["seed"], "validation", language, n["normalized_content_sha256"]]))
        for i, row in enumerate(rows):
            row["split"] = "validation" if i < spec["validation_per_language"] else "train"
    if len({n["component_sha256"] for n in selected}) != len(selected):
        raise AssertionError("A component was used more than once")
    return selected, {"near_pairs": near_count, "near_protected_candidate_pairs": boundary_count,
                      "exact_link_operations": exact_edges, "candidate_nodes_rejected_in_protected_components": rejected_protected,
                      "selected_counts": counts}


def metadata(row):
    names = ("language", "id", "source_file", "row_index", "normalized_content_sha256", "title_sha256",
             "raw_content_sha256", "raw_title_sha256", "rank", "component_sha256", "split",
             "article_tokens", "prompt_tokens", "target_tokens", "sequence_tokens", "url_hashes")
    return {name: row[name] for name in names}
