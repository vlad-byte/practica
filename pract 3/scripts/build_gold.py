"""Склейка выборки и меток в итоговый gold-датасет + статистика классов."""
import json
from pathlib import Path

import pandas as pd

VALID_COMPONENT = {"ui", "logic", "data", "network", "auth", "system", "none"}
VALID_QUALITY = {"functional", "reliability", "performance", "usability", "security", "portability", "none"}

sample = pd.read_csv("data/gold/gold_sample_300.csv")

rows = []
for p in sorted(Path("data/gold/labels").glob("batch*.jsonl")):
    for line in p.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
labels = pd.DataFrame(rows)

assert labels["gold_id"].is_unique, "дубли gold_id"
assert set(labels["gold_id"]) == set(sample["gold_id"]), "не все отзывы размечены"
assert labels["component"].isin(VALID_COMPONENT).all(), "невалидный component"
assert labels["quality"].isin(VALID_QUALITY).all(), "невалидный quality"
assert labels["severity"].isin([0, 1, 2, 3]).all(), "невалидный severity"
# согласованность: none/none <=> severity 0
bad = labels[(labels.component == "none") & (labels.quality == "none") & (labels.severity != 0)]
assert bad.empty, f"none/none с severity!=0: {bad.gold_id.tolist()}"
bad2 = labels[(labels.severity == 0) & ~((labels.component == "none") & (labels.quality == "none"))]
assert bad2.empty, f"severity=0 при непустых осях: {bad2.gold_id.tolist()}"

gold = sample.merge(labels, on="gold_id")
gold.to_csv("data/gold/gold_300_labeled.csv", index=False)
print("Сохранено:", len(gold), "строк -> data/gold/gold_300_labeled.csv")
print("\n== component ==\n", gold["component"].value_counts())
print("\n== quality ==\n", gold["quality"].value_counts())
print("\n== severity ==\n", gold["severity"].value_counts().sort_index())
print("\n== component x quality (топ ячеек) ==")
print(gold.groupby(["component", "quality"]).size().sort_values(ascending=False).head(12))
