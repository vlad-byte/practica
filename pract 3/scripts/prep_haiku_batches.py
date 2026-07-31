"""Готовит батчи eval-отзывов для разметки Haiku-субагентами (файловый обмен)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from taxonomy_prompt import eval_split

OUT = Path("data/gold/haiku_bench")
OUT.mkdir(parents=True, exist_ok=True)

gold = pd.read_csv("data/gold/gold_300_labeled.csv")
ev = eval_split(gold)[["gold_id", "review"]]

N_BATCHES = 6
for i in range(N_BATCHES):
    part = ev.iloc[i::N_BATCHES]
    lines = [f"[{r.gold_id}] {' '.join(str(r.review).split())}" for r in part.itertuples()]
    (OUT / f"batch_{i+1:02d}.txt").write_text("\n".join(lines))
    print(f"batch_{i+1:02d}.txt: {len(part)} отзывов")
print("Всего:", len(ev))
