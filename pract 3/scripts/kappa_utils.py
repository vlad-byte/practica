"""Метрики согласия между gold-разметкой и предсказаниями YandexGPT."""
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def evaluate(gold: pd.DataFrame, pred: pd.DataFrame) -> dict:
    df = gold.merge(pred, on="gold_id", suffixes=("_gold", "_pred"))
    assert len(df) == len(pred), "часть предсказаний не сматчилась с gold"

    report = {"n": len(df)}
    for axis in ["component", "quality"]:
        g, p = df[f"{axis}_gold"], df[f"{axis}_pred"]
        labels = sorted(set(g) | set(p))
        report[axis] = {
            "kappa": round(cohen_kappa_score(g, p, labels=labels), 4),
            "accuracy": round((g == p).mean(), 4),
            "labels": labels,
            "confusion_matrix": confusion_matrix(g, p, labels=labels).tolist(),
            "per_class_recall": {
                lab: round((p[g == lab] == lab).mean(), 4) if (g == lab).sum() else None
                for lab in labels
            },
        }

    g, p = df["severity_gold"], df["severity_pred"]
    report["severity"] = {
        "kappa_quadratic": round(cohen_kappa_score(g, p, weights="quadratic"), 4),
        "accuracy": round((g == p).mean(), 4),
        "mean_abs_error": round((g - p).abs().mean(), 4),
    }
    return report


def save_report(report: dict, path: str):
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def print_report(version: str, report: dict):
    print(f"\n=== {version} (n={report['n']}) ===")
    for axis in ["component", "quality"]:
        r = report[axis]
        print(f"  {axis:10s} kappa={r['kappa']:+.3f}  acc={r['accuracy']:.3f}")
    r = report["severity"]
    print(f"  severity   kappa_quad={r['kappa_quadratic']:+.3f}  acc={r['accuracy']:.3f}  MAE={r['mean_abs_error']:.3f}")
