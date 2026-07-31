"""Прогон одной версии промпта YandexGPT по eval-выборке gold-датасета,
подсчёт каппы и сохранение результатов итерации на диск.

Использование: ./.venv/bin/python scripts/run_iteration.py <version_name>
Конфигурация версий — в VERSIONS ниже; правится вручную между итерациями.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from taxonomy_prompt import (
    build_system_prompt, eval_split, REVIEW_SCHEMA_BASE, REVIEW_SCHEMA_WITH_REASONING,
)
from yandex_client import call_structured, YandexGPTError, YandexGPTModerationBlocked
from kappa_utils import evaluate, save_report, print_report

ITER_DIR = Path("data/gold/iterations")
ITER_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = ITER_DIR / "summary.csv"

# ── Конфигурация промпт-итераций ────────────────────────────────────────────
# extra_rules заполняются по итогам анализа ошибок предыдущей версии.

EXTRA_RULES_V5 = """\
7. reliability vs functional (biggest confusion so far): if the user attempted an action/flow and it \
failed to complete, produced no result, threw an error, hung, or used to work and stopped working \
(a regression) — classify as reliability, even without an explicit crash/freeze word. Typical phrases: \
"can't get X to work", "doesn't sync/backup/download/load/focus/save", "no longer works", \
"used to work, now it doesn't", "shows nothing", "fails with an error". \
Reserve functional for: (a) explicit feature requests ("please add X"), (b) a feature that runs and \
completes but gives a wrong/incomplete/unexpected RESULT rather than failing to run, \
(c) a capability that was never implemented at all.
8. functional vs usability: usability means the feature/setting/control ALREADY EXISTS and basically \
works, but is hard to find, confusing, or awkward to operate (interaction/design problem). \
If a capability, option, level of customization, or control does NOT EXIST AT ALL \
(e.g. "can't change the color", "no zoom function", "can't bulk-delete", "can't adjust difficulty", \
"missing a button for X") — that is a MISSING capability -> functional, not usability, even if it concerns \
a UI-level setting. A feature producing INCORRECT or unexpected output/behavior (wrong highlighting, wrong \
color rendering, wrong results) is also functional, not usability.
9. Praise-with-caveat: many reviews are mostly positive but contain a real, concrete complaint or gap \
buried in a subordinate clause (e.g. "it's awesome but doesn't have every song I want", \
"good app, could use more artists", "great, only wish it supported X"). Classify these by the concrete \
complaint, NOT as none/none — reserve component=none/quality=none strictly for reviews with NO concrete \
complaint, gap, or requested capability at all, regardless of how positive the overall tone is.
10. reliability vs portability exception: rule 7 above ("no longer works", "doesn't work") does NOT apply \
when the failure is tied to a SPECIFIC device model or OS version (e.g. "doesn't work on Lollipop", \
"not working on MIUI 8", "broken on S7 Edge", "worked on my old phone, not on the new one"). \
That is a portability problem, not reliability, even though the wording overlaps with rule 7's trigger \
phrases. Use reliability only when the failure is NOT tied to a named device model or OS version, or when \
it started after the APP ITSELF was updated on the same device with no OS/device change mentioned \
(that is a regression, still reliability). An OS version update (e.g. "since installing Android 4.4.4") \
still counts as portability, not reliability.
"""

VERSIONS = {
    "v1_zeroshot": dict(
        description="Zero-shot: только таксономия и правила, без примеров.",
        use_fewshot=False, use_rationale=False, use_reasoning=False,
        extra_rules="", model="yandexgpt-lite",
    ),
    "v2_fewshot": dict(
        description="+ 21 few-shot пример (review -> labels), без rationale.",
        use_fewshot=True, use_rationale=False, use_reasoning=False,
        extra_rules="", model="yandexgpt-lite",
    ),
    "v3_fewshot_rationale": dict(
        description="+ rationale (объяснение 'почему') к каждому few-shot примеру.",
        use_fewshot=True, use_rationale=True, use_reasoning=False,
        extra_rules="", model="yandexgpt-lite",
    ),
    "v4_reasoning": dict(
        description="+ поле reasoning в schema (модель кратко объясняет выбор перед метками).",
        use_fewshot=True, use_rationale=True, use_reasoning=True,
        extra_rules="", model="yandexgpt-lite",
    ),
    "v5_targeted_rules": dict(
        description="+ точечные правила по итогам анализа ошибок v2/v3 "
                     "(reliability-vs-functional, functional-vs-usability, praise-with-caveat).",
        use_fewshot=True, use_rationale=True, use_reasoning=True,
        extra_rules=EXTRA_RULES_V5, model="yandexgpt-lite",
    ),
    "v6_portability_fix": dict(
        description="+ правило-исключение: device/OS-specific breakage -> portability, "
                     "не reliability (правило 7 из v5 их переоценивало).",
        use_fewshot=True, use_rationale=True, use_reasoning=True,
        extra_rules=EXTRA_RULES_V5, model="yandexgpt-lite",
    ),
}


def label_one(gold_id: int, review: str, system_prompt: str, schema: dict, model: str) -> dict:
    try:
        r = call_structured(system_prompt, review, schema, model=model)
        return {"gold_id": gold_id, "component": r.get("component"), "quality": r.get("quality"),
                "severity": r.get("severity"), "reasoning": r.get("reasoning", ""), "error": None}
    except YandexGPTModerationBlocked as e:
        return {"gold_id": gold_id, "component": None, "quality": None, "severity": None,
                "reasoning": "", "error": f"MODERATION_BLOCKED: {e}"}
    except YandexGPTError as e:
        return {"gold_id": gold_id, "component": None, "quality": None, "severity": None,
                "reasoning": "", "error": str(e)}


def run(version: str):
    cfg = VERSIONS[version]
    gold = pd.read_csv("data/gold/gold_300_labeled.csv")
    ev = eval_split(gold)

    system_prompt = build_system_prompt(
        gold, use_fewshot=cfg["use_fewshot"], use_rationale=cfg["use_rationale"],
        extra_rules=cfg["extra_rules"],
    )
    schema = REVIEW_SCHEMA_WITH_REASONING if cfg["use_reasoning"] else REVIEW_SCHEMA_BASE

    out_dir = ITER_DIR / version
    out_dir.mkdir(exist_ok=True)
    (out_dir / "system_prompt.txt").write_text(system_prompt)

    print(f"[{version}] eval set = {len(ev)} отзывов, модель={cfg['model']}, "
          f"few-shot={cfg['use_fewshot']}, rationale={cfg['use_rationale']}, reasoning={cfg['use_reasoning']}")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(label_one, row.gold_id, row.review, system_prompt, schema, cfg["model"]): row.gold_id
            for row in ev.itertuples()
        }
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 50 == 0:
                print(f"  ... {done}/{len(ev)}")

    pred = pd.DataFrame(results)
    errors = pred[pred.error.notna()]
    moderation = errors[errors.error.str.startswith("MODERATION_BLOCKED", na=False)]
    other_errors = errors[~errors.index.isin(moderation.index)]
    if not errors.empty:
        print(f"  ВНИМАНИЕ: {len(moderation)} заблокировано контент-фильтром, "
              f"{len(other_errors)} других ошибок API:")
        print(errors[["gold_id", "error"]].to_string(index=False))
    pred_ok = pred[pred.error.isna()].drop(columns=["error"])
    pred_ok.to_csv(out_dir / "predictions.csv", index=False)

    report = evaluate(gold, pred_ok)
    report["version"] = version
    report["description"] = cfg["description"]
    report["model"] = cfg["model"]
    report["elapsed_sec"] = round(time.time() - t0, 1)
    report["n_errors"] = len(other_errors)
    report["n_moderation_blocked"] = len(moderation)
    save_report(report, out_dir / "metrics.json")
    print_report(version, report)

    summary_row = {
        "version": version,
        "description": cfg["description"],
        "model": cfg["model"],
        "n_eval": report["n"],
        "n_errors": len(other_errors),
        "n_moderation_blocked": len(moderation),
        "component_kappa": report["component"]["kappa"],
        "component_acc": report["component"]["accuracy"],
        "quality_kappa": report["quality"]["kappa"],
        "quality_acc": report["quality"]["accuracy"],
        "severity_kappa_quad": report["severity"]["kappa_quadratic"],
        "severity_mae": report["severity"]["mean_abs_error"],
        "elapsed_sec": report["elapsed_sec"],
    }
    summary = pd.read_csv(SUMMARY_PATH) if SUMMARY_PATH.exists() else pd.DataFrame(columns=list(summary_row))
    summary = summary[summary.version != version]  # перезаписываем при повторном запуске той же версии
    summary = pd.concat([summary, pd.DataFrame([summary_row])], ignore_index=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"\nСохранено: {out_dir}/predictions.csv, {out_dir}/metrics.json; сводка -> {SUMMARY_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in VERSIONS:
        print(f"Использование: run_iteration.py <{'|'.join(VERSIONS)}>")
        sys.exit(1)
    run(sys.argv[1])
