"""Locate bounded claim evidence for the unchanged twelve review examples.

No inference, translation service, semantic labels or frozen-run mutation.
Public JSON contains hashes/offsets; source excerpts stay in ignored outputs/.
"""

import difflib
import hashlib
import json
import re

from cmhg_main_common import ROOT, file_hash, read_csv, read_json, text_hash
from evaluate_cmhg_outputs import normalize_text, read_jsonl


ANCHORS = {
    ("bo", "14559"): ["བཀྲ་ཚེ", "འགོས"],
    ("bo", "2136"): ["མཇུག་སྒྲིལ", "ལྷ་སར་ཚོགས་པ་རེད།"],
    ("bo", "77545"): ["དཔལ་འབྱོར་ཁེ་ཕན", "གནོད་པར་མི་རུང་བའི་རྩ་དོན"],
    ("ug", "23467"): ["باش تېما", "يۇقىرى سۈپەتلىك تەرەققىيات"],
    ("ug", "46426"): ["ئەھمەتلىك", "پارتىيەنىڭ رەھبەرلىكى"],
    ("ug", "48794"): ["ۋاڭ چياڭغا", "بۇيرۇقنامە", "بۇيرۇق بېرىدۇ"],
    ("ug", "13458"): ["تەكلىپ تەكشۈرۈش ئەھۋالى", "تەكلىپ تەكشۈرۈشىنى ئۆتكۈزۈپ بولدى"],
}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def positions(text, term):
    return [[m.start(), m.end()] for m in re.finditer(re.escape(term), text)]


def preserve_or_write(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Existing evidence differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)


def main():
    run = ROOT / "outputs/cmhg_main_v1_direct"
    v2_path = ROOT / "results/cmhg_representative_review_v2.json"
    detail_path = ROOT / "outputs/cmhg_representative_review_v2/review_details.json"
    v2, details = read_json(v2_path), read_json(detail_path)
    for relative, expected in v2["sources_sha256"].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError(f"Changed v2 source: {relative}")
    config_path = ROOT / "experiments/cmhg_main_v1/protocol.json"
    config = read_json(config_path)
    generation = {(r["language"], r["article_id"]): r for r in read_jsonl(run / "generation.jsonl")}
    draft_path = run / "review_draft.json"
    draft = read_json(draft_path)
    keys = {(r["language"], r["article_id"]) for r in draft}
    for rows in [v2["examples"], details["examples"]]:
        if len(rows) != 12 or {(r["language"], r["article_id"]) for r in rows} != keys:
            raise ValueError("The original twelve examples must remain unchanged")
    sources = {}
    for language in config["languages"]:
        path = ROOT / "data/raw/cmhg" / config["dataset_revision"] / language / "average_score_4_or_higher.csv"
        sources[language] = {r["id"].strip(): r for r in read_csv(path)}
    private, public = [], []
    for old in details["examples"]:
        key = old["language"], old["article_id"]
        row = generation[key]
        raw = sources[key[0]][key[1]]
        body, pred, ref = map(normalize_text, (raw["content"], row["prediction"], row["reference_title"]))
        if (body != old["normalized_article"] or pred != old["prediction"]
                or ref != old["reference_title"] or normalize_text(raw["title"]) != ref
                or text_hash(body) != row["normalized_content_sha256"]):
            raise ValueError("Original CSV, saved predictions and v2 packet do not agree")
        spans = []
        for term in ANCHORS.get(key, []):
            spans.append({"term": term, "matching_rule": "literal substring; not a word or semantic equivalence test",
                          "offsets": {name: positions(text, term) for name, text in
                                      [("body", body), ("reference", ref), ("prediction", pred)]}})
        match = difflib.SequenceMatcher(None, pred, body, autojunk=False).find_longest_match()
        entry = {"language": key[0], "article_id": key[1], "stratum": old["stratum"],
                 "full_semantic_correctness": "unconfirmed", "human_reviewed": False,
                 "axes_ai_draft": {"central_content": "undetermined", "entities_numbers": "undetermined",
                                   "language_script": "undetermined",
                                   "headline_form": "problem: adjacent repetition" if old["tandem_repeat"] else "undetermined"},
                 "normalized_sha256": {"body": sha(body), "reference": sha(ref), "prediction": sha(pred)},
                 "body_characters": len(body), "reference_characters": len(ref), "prediction_characters": len(pred),
                 "full_prediction_in_body_offsets": positions(body, pred),
                 "reference_in_body_offsets": positions(body, ref), "body_starts_with_reference": body.startswith(ref),
                 "title_substring_flag_in_original_run": row["title_substring_in_body"],
                 "longest_source_match": {"prediction_start": match.a, "body_start": match.b, "characters": match.size},
                 "anchors": spans}
        if key == ("mn", "20713"):
            start = pred.index("72")
            suffix = pred[start:]
            entry["numeric_predicate_suffix"] = {"prediction_start": start, "characters": len(suffix),
                                                 "body_offsets": positions(body, suffix), "sha256": sha(suffix)}
            if len(suffix) != 31 or not positions(body, suffix):
                raise ValueError("Expected numeric-predicate suffix not found")
        if key == ("mn", "2683"):
            if not body.startswith(ref) or len(body) != 326 or len(ref) != 214 or not row["title_substring_in_body"]:
                raise ValueError("Expected source-title overlap not found")
            entry["after_reference_characters"] = len(body) - len(ref)
        if key == ("mn", "29929") and not body.startswith(pred):
            raise ValueError("Expected complete prediction at body start not found")
        public.append(entry)
        private.append({**entry, "body": body, "reference": ref, "prediction": pred,
                        "evidence_contexts": [{"term": s["term"], "body_contexts":
                            [{"start": max(0, a-100), "end": min(len(body), b+140),
                              "text": body[max(0, a-100):min(len(body), b+140)]}
                             for a, b in s["offsets"]["body"]]} for s in spans]})
    paths = [v2_path, detail_path, draft_path, config_path, ROOT / "tools/inspect_cmhg_claim_evidence.py"]
    report = {"review_id": "cmhg_representative_review_v3", "date_jst": "2026-12-07",
              "scope": "posthoc bounded claim-evidence inspection; no independent semantic evaluation",
              "reviewer": "Codex assistant; exact model identifier unavailable in this session",
              "human_confirmation": "absent", "sampling": "original twelve examples unchanged",
              "coordinate_system": "NFC + whitespace collapse + strip; zero-based codepoint offsets, exclusive ends",
              "sources_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in paths},
              "examples": public}
    preserve_or_write(ROOT / "results/cmhg_representative_review_v3.json", report)
    preserve_or_write(ROOT / "outputs/cmhg_representative_review_v3/claim_evidence.json",
                      {**report, "examples": private})
    print(json.dumps({"examples_verified": len(public), "original_sample_unchanged": True,
                      "source_prediction_packet_alignment": "passed", "semantic_labels_confirmed": 0}))


if __name__ == "__main__":
    main()
