"""Чистый корпус для инференса BERT: те же фильтры мусора, что при отборе на разметку
(дедуп, 6-120 слов, ASCII>=0.9), но БЕЗ звёздных квот — весь осмысленный корпус."""
import pandas as pd

df = pd.read_parquet("data/raw/app_reviews.parquet").reset_index().rename(columns={"index": "review_id"})
df["n_words"] = df["review"].str.split().str.len()
df = df.drop_duplicates(subset=["review"]).query("6 <= n_words <= 120")
ascii_frac = df["review"].str.len().rdiv(df["review"].str.encode("ascii", "ignore").str.len())
df = df[ascii_frac >= 0.9]
df["review"] = df["review"].str.replace(r"\s+", " ", regex=True).str.strip()

out = df[["review_id", "package_name", "star", "review"]]
out.to_csv("data/mass/corpus_full_clean.csv", index=False)
print(f"{len(out)} отзывов, {out.package_name.nunique()} приложений -> data/mass/corpus_full_clean.csv")
