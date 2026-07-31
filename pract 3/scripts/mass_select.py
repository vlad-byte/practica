"""Отбор рабочего корпуса ~27k для массовой разметки + нарезка на батчи.

Фильтры «бессмысленных»: дубликаты, <6 или >120 слов, не-английский (ASCII-эвристика).
Стратегия: все 1-3★ (проблемные), 4-5★ — только с проблемными ключевыми словами + небольшая
случайная добавка (нужен класс none для обучения). Gold-отзывы исключены.
"""
import re
from pathlib import Path

import pandas as pd

SEED = 42
BATCH_SIZE = 120
OUT = Path("data/mass")
(OUT / "queue").mkdir(parents=True, exist_ok=True)
(OUT / "preds").mkdir(exist_ok=True)
(OUT / "raw").mkdir(exist_ok=True)

KW = re.compile(
    r"\b(crash|freez|bug|glitch|error|fail|broken|fix|slow|lag|battery|drain|memory|"
    r"login|log in|sign in|password|account|register|sync|backup|export|import|"
    r"permission|privacy|secure|ads|spam|track|install|update|upgrade|version|"
    r"connect|network|wifi|offline|download|upload|server|load|stuck|hang|"
    r"crashes|missing|can't|cant|won't|wont|doesn't|doesnt|unable|issue|problem)\b",
    re.I,
)

df = pd.read_parquet("data/raw/app_reviews.parquet").reset_index().rename(columns={"index": "review_id"})
df["n_words"] = df["review"].str.split().str.len()
df = df.drop_duplicates(subset=["review"]).query("6 <= n_words <= 120")
ascii_frac = df["review"].str.len().rdiv(df["review"].str.encode("ascii", "ignore").str.len())
df = df[ascii_frac >= 0.9]

gold_ids = set(pd.read_csv("data/gold/gold_sample_300.csv").orig_id)
df = df[~df.review_id.isin(gold_ids)]

has_kw = df.review.str.contains(KW)
s123 = df[df.star <= 3]
s123 = s123.sample(frac=1, random_state=SEED).groupby("package_name").head(5000)
if len(s123) > 21000:
    s123 = s123.sample(21000, random_state=SEED)
s4, s5 = df[df.star == 4], df[df.star == 5]
s4_kw = s4[has_kw].sample(min(3000, has_kw[s4.index].sum()), random_state=SEED)
s4_r = s4[~has_kw].sample(1000, random_state=SEED)
s5_kw = s5[has_kw].sample(min(1500, has_kw[s5.index].sum()), random_state=SEED)
s5_r = s5[~has_kw].sample(500, random_state=SEED)

sel = pd.concat([s123, s4_kw, s4_r, s5_kw, s5_r]).sample(frac=1, random_state=SEED)
sel[["review_id", "package_name", "star", "review"]].to_csv(OUT / "corpus_selected.csv", index=False)

for i in range(0, len(sel), BATCH_SIZE):
    part = sel.iloc[i : i + BATCH_SIZE]
    lines = [f"[{r.review_id}] {' '.join(str(r.review).split())}" for r in part.itertuples()]
    (OUT / "queue" / f"batch_{i // BATCH_SIZE + 1:04d}.txt").write_text("\n".join(lines))

print(f"итого {len(sel)}: 1-3★={len(s123)}, 4★kw={len(s4_kw)}+r={len(s4_r)}, "
      f"5★kw={len(s5_kw)}+r={len(s5_r)}; батчей {(len(sel) + BATCH_SIZE - 1) // BATCH_SIZE}")
