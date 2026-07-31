"""Мажоритарное голосование по нескольким прогонам Haiku: мода по осям, медиана по severity.
Использование: majority_vote.py <dir> <out_file> <prefix1> <prefix2> ...
"""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

d = Path(sys.argv[1])
out = d / sys.argv[2]
runs = []
for prefix in sys.argv[3:]:
    rows = {}
    for p in sorted(d.glob(f"{prefix}*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["gold_id"]] = r
    runs.append(rows)

ids = set().union(*[set(r) for r in runs])
merged = []
for gid in sorted(ids):
    votes = [r[gid] for r in runs if gid in r]
    row = {"gold_id": gid}
    for ax in ["component", "quality"]:
        row[ax] = Counter(v[ax] for v in votes).most_common(1)[0][0]
    row["severity"] = int(median(v["severity"] for v in votes))
    merged.append(row)
out.write_text("\n".join(json.dumps(r) for r in merged) + "\n")
print(f"голосование: {len(runs)} прогонов, {len(merged)} отзывов -> {out}")
