"""Стратифицированная выборка ~300 отзывов для gold-разметки.

Стратегия:
- дедупликация по тексту, фильтр длины (6..120 слов);
- лимит 8 отзывов на приложение, чтобы com.google.android.gms не задавил выборку;
- перекос в сторону 1-3 звёзд (там проблемы), но 4-5 звёзд тоже берём
  (класс none + отзывы вида "great but X").
"""
import pandas as pd

SEED = 42
QUOTA = {1: 75, 2: 45, 3: 60, 4: 60, 5: 60}  # итого 300
MAX_PER_APP = 8

df = pd.read_parquet("data/raw/app_reviews.parquet")
df["n_words"] = df["review"].str.split().str.len()
df = (
    df.drop_duplicates(subset=["review"])
      .query("6 <= n_words <= 120")
      .reset_index()
      .rename(columns={"index": "orig_id"})
)
print("После фильтров:", len(df))

parts = []
for star, n in QUOTA.items():
    pool = df[df["star"] == star].sample(frac=1, random_state=SEED)
    pool = pool.groupby("package_name").head(MAX_PER_APP)
    parts.append(pool.head(n))

sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
sample["gold_id"] = range(1, len(sample) + 1)
sample = sample[["gold_id", "orig_id", "package_name", "star", "review"]]
sample.to_csv("data/gold/gold_sample_300.csv", index=False)
print("Выборка:", len(sample), "строк;", sample["package_name"].nunique(), "приложений")
print(sample["star"].value_counts().sort_index())
