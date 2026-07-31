"""Считает каппу Haiku-субагентов: склеивает pred_*.jsonl и сравнивает с gold.

Использование: score_haiku.py <run_name> [dir]  (dir по умолчанию data/gold/haiku_bench)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from taxonomy_prompt import eval_split, COMPONENTS, QUALITIES
from kappa_utils import evaluate, save_report, print_report

run_name = sys.argv[1] if len(sys.argv) > 1 else "haiku_v6"
bench_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/gold/haiku_bench")
pattern = sys.argv[3] if len(sys.argv) > 3 else "pred_*.jsonl"

rows = []
for p in sorted(bench_dir.glob(pattern)):
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
pred = pd.DataFrame(rows)

gold = pd.read_csv("data/gold/gold_300_labeled.csv")
ev_ids = set(eval_split(gold).gold_id)

# валидация
dupes = pred[pred.gold_id.duplicated()]
if not dupes.empty:
    print(f"ВНИМАНИЕ: {len(dupes)} дублей gold_id, беру первое вхождение")
    pred = pred.drop_duplicates(subset="gold_id", keep="first")
missing = ev_ids - set(pred.gold_id)
extra = set(pred.gold_id) - ev_ids
if missing:
    print(f"ВНИМАНИЕ: не размечено {len(missing)}: {sorted(missing)}")
if extra:
    print(f"ВНИМАНИЕ: лишние id (выброшены): {sorted(extra)}")
    pred = pred[pred.gold_id.isin(ev_ids)]
bad_c = pred[~pred.component.isin(COMPONENTS)]
bad_q = pred[~pred.quality.isin(QUALITIES)]
if not bad_c.empty or not bad_q.empty:
    print(f"ВНИМАНИЕ: невалидные метки, выброшены: {bad_c.gold_id.tolist()} {bad_q.gold_id.tolist()}")
    pred = pred[pred.component.isin(COMPONENTS) & pred.quality.isin(QUALITIES)]
pred["severity"] = pred.severity.astype(int).clip(0, 3)

report = evaluate(gold, pred)
report["version"] = run_name
report["annotator"] = "claude-haiku subagents"
save_report(report, bench_dir / f"metrics_{run_name}.json")
pred.to_csv(bench_dir / f"predictions_{run_name}.csv", index=False)
print_report(run_name, report)

# дописываем в общий summary итераций
SUMMARY = Path("data/gold/iterations/summary.csv")
summary = pd.read_csv(SUMMARY)
summary = summary[summary.version != run_name]
summary = pd.concat([summary, pd.DataFrame([{
    "version": run_name,
    "description": f"Haiku-субагенты, промпт v6 (файловый бенч, {len(pred)} отзывов)",
    "model": "claude-haiku-4-5",
    "n_eval": report["n"],
    "n_errors": len(missing),
    "component_kappa": report["component"]["kappa"],
    "component_acc": report["component"]["accuracy"],
    "quality_kappa": report["quality"]["kappa"],
    "quality_acc": report["quality"]["accuracy"],
    "severity_kappa_quad": report["severity"]["kappa_quadratic"],
    "severity_mae": report["severity"]["mean_abs_error"],
}])], ignore_index=True)
summary.to_csv(SUMMARY, index=False)
print(f"Сводка обновлена: {SUMMARY}")
