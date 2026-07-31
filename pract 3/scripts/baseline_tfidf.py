"""TF-IDF бейзлайн: LogReg и LinearSVC по трём осям.

Оценка: (1) отложенный тест 15% от labeled_27k (метки Haiku),
        (2) gold eval (279 отзывов, метки Claude) — внешний бенчмарк, сравним с каппами LLM.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from taxonomy_prompt import eval_split

df = pd.read_csv("data/mass/labeled_27k.csv")
gold = pd.read_csv("data/gold/gold_300_labeled.csv")
gev = eval_split(gold)

tr, te = train_test_split(df, test_size=0.15, random_state=42, stratify=df.component)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000,
                      sublinear_tf=True, strip_accents="unicode", lowercase=True)
Xtr = vec.fit_transform(tr.review)
Xte = vec.transform(te.review)
Xg = vec.transform(gev.review)

results = {}
for axis in ["component", "quality", "severity"]:
    ytr, yte, yg = tr[axis], te[axis], gev[axis]
    for name, clf in [
        ("logreg", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", n_jobs=-1)),
        ("linearsvc", LinearSVC(C=0.5, class_weight="balanced")),
    ]:
        clf.fit(Xtr, ytr)
        pte, pg = clf.predict(Xte), clf.predict(Xg)
        results[f"{axis}/{name}"] = {
            "test_acc": round(accuracy_score(yte, pte), 4),
            "test_macro_f1": round(f1_score(yte, pte, average="macro"), 4),
            "gold_acc": round(accuracy_score(yg, pg), 4),
            "gold_macro_f1": round(f1_score(yg, pg, average="macro"), 4),
            "gold_kappa": round(cohen_kappa_score(yg, pg), 4) if axis != "severity"
                          else round(cohen_kappa_score(yg, pg, weights="quadratic"), 4),
        }
        print(f"\n===== {axis} / {name} =====")
        print({k: v for k, v in results[f'{axis}/{name}'].items()})
        if name == "logreg":
            print("-- per-class на тесте 15% --")
            print(classification_report(yte, pte, zero_division=0, digits=3))

Path("data/mass/baseline_metrics.json").write_text(json.dumps(results, indent=2))
print("сохранено -> data/mass/baseline_metrics.json")
