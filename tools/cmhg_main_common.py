"""Shared, dependency-free integrity rules for the fixed CMHG main experiment."""

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def text_hash(text):
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_csv(path):
    csv.field_size_limit(2**31 - 1)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV: {path}")
            yield row


def strict_choice(text):
    text = text.strip()
    return text if re.fullmatch(r"[1-4]", text) else None


def grams(text, n=5):
    text = re.sub(r"\s+", "", normalize(text))
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def near_pairs(sets, numerator=4, denominator=5):
    """Exact Jaccard threshold join using globally ordered prefix filtering.

    Returns all pairs at or above 4/5 by default. This is exhaustive for the
    specified shingle-set metric, not for semantic/paraphrase similarity.
    """
    if not 0 < numerator <= denominator:
        raise ValueError("Invalid Jaccard threshold")
    frequencies = Counter(item for items in sets for item in items)
    index = defaultdict(list)
    for current in sorted(range(len(sets)), key=lambda i: (len(sets[i]), i)):
        items = sets[current]
        size = len(items)
        if not size:
            continue
        prefix_len = size - (numerator * size + denominator - 1) // denominator + 1
        prefix = sorted(items, key=lambda item: (frequencies[item], item))[:prefix_len]
        candidates = set()
        for item in prefix:
            for other in index[item]:
                if len(sets[other]) * denominator >= size * numerator:
                    candidates.add(other)
        for other in sorted(candidates):
            intersection = len(items & sets[other])
            union = size + len(sets[other]) - intersection
            if intersection * denominator >= union * numerator:
                yield other, current, intersection / union
        for item in prefix:
            index[item].append(current)


class Components:
    def __init__(self, n):
        self.parents = list(range(n))

    def find(self, i):
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def first_line_title(row):
    lines = [normalize(line) for line in row["content"].splitlines() if normalize(line)]
    return bool(lines and lines[0] == normalize(row["title"]))


def mean_ci(values, seed=42, samples=2000):
    """Percentile article bootstrap; use paired differences for condition tests."""
    import random
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    distribution = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    return {"mean": sum(values) / n,
            "ci95": [distribution[math.floor((samples - 1) * .025)],
                     distribution[math.ceil((samples - 1) * .975)]],
            "method": "article bootstrap percentile", "resamples": samples, "seed": seed}
