"""Карта сигналов: Fightin' Words (Monroe et al., log-odds с информативным априором Дирихле)
по ячейкам «компонент × качество» на предсказаниях BERT по 133k отзывов.

Выход:
  data/signal_map/signal_map_full.csv  — все значимые термы (|z| >= 2.58, p<0.01)
  data/signal_map/cell_counts.csv      — тепловая карта: число отзывов в ячейках
  data/signal_map/SIGNAL_MAP.md        — читаемая карта: топ-термы на ячейку с весами
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

OUT = Path("data/signal_map")
OUT.mkdir(exist_ok=True)

MIN_CELL = 150        # ячейки меньше не анализируем (мало статистики)
PRIOR_A0 = 100.0      # сила априора Дирихле
Z_CUT = 2.58          # p < 0.01
TOP_K = 15

corpus = pd.read_csv("data/mass/corpus_full_clean.csv")
pred = pd.read_csv("data/mass/predictions_full.csv")
df = corpus.merge(pred, on="review_id")
prob = df[(df.component != "none") & (df.quality != "none")].copy()
print(f"всего {len(df)}, проблемных (обе оси != none): {len(prob)}")

stop = set(ENGLISH_STOP_WORDS) | {"app", "apps", "application", "phone", "really", "just", "like",
                                   "good", "great", "please", "use", "using", "used", "dont", "don",
                                   "doesn", "isn", "won", "cant", "im", "ive", "thanks", "thank"}
vec = CountVectorizer(ngram_range=(1, 2), min_df=20, stop_words=list(stop),
                      token_pattern=r"(?u)\b[a-z][a-z]+\b", lowercase=True, binary=True)
X = vec.fit_transform(prob.review.astype(str))
vocab = np.array(vec.get_feature_names_out())
total = np.asarray(X.sum(0)).ravel()          # встречаемость терма во всём проблемном корпусе
prior = PRIOR_A0 * total / total.sum()        # информативный априор по частотам корпуса

cells = (prob.groupby(["component", "quality"]).size()
             .sort_values(ascending=False).rename("n_reviews").reset_index())
cells.to_csv(OUT / "cell_counts.csv", index=False)

rows = []
for comp, qual, n in cells.itertuples(index=False):
    if n < MIN_CELL:
        continue
    mask = ((prob.component == comp) & (prob.quality == qual)).values
    y1 = np.asarray(X[mask].sum(0)).ravel()
    y2 = total - y1
    n1, n2 = y1.sum(), y2.sum()
    a = prior
    # лог-отношения шансов с априором + z-оценка (Fightin' Words)
    delta = (np.log((y1 + a) / (n1 + PRIOR_A0 - y1 - a))
             - np.log((y2 + a) / (n2 + PRIOR_A0 - y2 - a)))
    var = 1.0 / (y1 + a) + 1.0 / (y2 + a)
    z = delta / np.sqrt(var)
    sev = prob.loc[mask, "severity"].values
    for i in np.where((z >= Z_CUT) & (y1 >= 5))[0]:
        term_mask = np.asarray(X[mask][:, i].todense()).ravel() > 0
        rows.append({"component": comp, "quality": qual, "term": vocab[i],
                     "z": round(float(z[i]), 2), "count_in_cell": int(y1[i]),
                     "cell_size": int(n),
                     "mean_severity": round(float(sev[term_mask].mean()), 2)})

sig = (pd.DataFrame(rows)
         .sort_values(["component", "quality", "z"], ascending=[True, True, False]))
sig.to_csv(OUT / "signal_map_full.csv", index=False)
print(f"значимых сигналов: {len(sig)} в {sig.groupby(['component','quality']).ngroups} ячейках")

# --- читаемая карта ---
md = ["# Карта сигналов: ключевое слово → (компонент, качество, вес)\n",
      f"Корпус: {len(df)} отзывов, из них проблемных {len(prob)}. Метод: Fightin' Words "
      f"(log-odds с априором Дирихле), значимость |z| ≥ {Z_CUT} (p<0.01). "
      "Вес сигнала = z-оценка; mean_sev = средняя серьёзность отзывов с этим термом в ячейке.\n",
      "## Распределение проблем по ячейкам (число отзывов)\n"]
pivot = cells.pivot(index="component", columns="quality", values="n_reviews").fillna(0).astype(int)
md.append(pivot.to_markdown() + "\n")
md.append("## Топ-сигналы по ячейкам\n")
for (comp, qual), g in sig.groupby(["component", "quality"], sort=False):
    top = g.head(TOP_K)
    n = top.cell_size.iloc[0]
    md.append(f"### {comp} × {qual}  ({n} отзывов)\n")
    md.append("| терм | z | в ячейке | ср. серьёзность |\n|---|---|---|---|")
    for r in top.itertuples():
        md.append(f"| {r.term} | {r.z} | {r.count_in_cell} | {r.mean_severity} |")
    md.append("")
(OUT / "SIGNAL_MAP.md").write_text("\n".join(md))
print("-> data/signal_map/SIGNAL_MAP.md")
