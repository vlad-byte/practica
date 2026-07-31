"""Быстрый EDA датасета sealuzh/app_reviews."""
import pandas as pd

pd.set_option("display.width", 200)

df = pd.read_parquet("data/raw/app_reviews.parquet")
print("Строк:", len(df))
print("Колонки:", list(df.columns))
print("\nЗвёзды:\n", df["star"].value_counts().sort_index())
print("\nУникальных приложений:", df["package_name"].nunique())
print("\nТоп-10 приложений:\n", df["package_name"].value_counts().head(10))

df["n_words"] = df["review"].str.split().str.len()
print("\nДлина в словах (квантили):\n", df["n_words"].quantile([0.25, 0.5, 0.75, 0.9, 0.99]))
print("\nДубликатов текста:", df.duplicated(subset=["review"]).sum())
print("\nПримеры отзывов:")
for _, r in df.sample(5, random_state=1).iterrows():
    print(f"  [{r.star}★ {r.package_name}] {r.review[:140]}")
