"""Склейка preds/*.jsonl с корпусом в итоговый размеченный датасет."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("data/mass")
rows = [json.loads(l) for f in sorted((ROOT / "preds").glob("*.jsonl"))
        for l in f.read_text().splitlines() if l.strip()]
pred = pd.DataFrame(rows).drop_duplicates(subset="review_id")

corpus = pd.read_csv(ROOT / "corpus_selected.csv")
df = corpus.merge(pred, on="review_id", how="inner")
df.to_csv(ROOT / "labeled_27k.csv", index=False)

miss = set(corpus.review_id) - set(pred.review_id)
print(f"корпус {len(corpus)}, меток {len(pred)}, итог {len(df)}, не размечено {len(miss)}")
print("component:", dict(Counter(df.component)))
print("quality:", dict(Counter(df.quality)))
print("severity:", dict(sorted(Counter(df.severity).items())))
(ROOT / "unlabeled_ids.txt").write_text("\n".join(map(str, sorted(miss))))
