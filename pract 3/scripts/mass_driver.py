"""Автономный драйвер массовой разметки через `claude -p --model haiku`.

- Идёт по data/mass/queue/batch_*.txt; готовые (есть preds/*.jsonl) пропускает — рестарт безопасен.
- Каждый батч: промпт = mass_guide.txt + отзывы -> haiku -> валидация -> preds/batch_NNNN.jsonl.
- Частично валидный ответ (>=90% id) принимается, недостающие id пишутся в missing_ids.txt.
- Ошибки CLI (лимиты) не тратят попытки: после серии подряд неудач драйвер спит 20 минут и продолжает.
- Прогресс — в data/mass/driver.log. Остановить: создать файл data/mass/STOP.

Запуск: ./.venv/bin/python scripts/mass_driver.py
"""
import json
import os
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent / "data/mass"
QUEUE, PREDS, RAW = ROOT / "queue", ROOT / "preds", ROOT / "raw"
LOG, STATE, MISSING, STOP = ROOT / "driver.log", ROOT / "state.json", ROOT / "missing_ids.txt", ROOT / "STOP"
GUIDE = (ROOT / "mass_guide.txt").read_text()

COMP = {"ui", "logic", "data", "network", "auth", "system", "none"}
QUAL = {"functional", "reliability", "performance", "usability", "security", "portability", "none"}
WORKERS = 4
MAX_ATTEMPTS = 3          # попытки на батч при мусорном (но успешном) ответе
ACCEPT_FRAC = 0.9         # доля валидных id, при которой батч принимается сразу
SLEEP_ON_LIMIT = 20 * 60  # пауза при упоре в лимит
MAX_SLEEP_CYCLES = 120    # 120*20мин = 40ч сна суммарно, потом выходим сами
CALL_TIMEOUT = 900
_state_lock = threading.Lock()


def run_claude(prompt: str, out_path: Path, timeout: int = CALL_TIMEOUT) -> int:
    """Запуск claude в своей группе процессов, stdout/stderr в файлы (не pipe).
    По таймауту убивается вся группа — дочерние процессы не подвешивают нас."""
    with open(out_path, "w") as out_f:
        proc = subprocess.Popen(
            ["claude", "-p", "--model", "haiku", "--dangerously-skip-permissions"],
            stdin=subprocess.PIPE, stdout=out_f, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        )
        try:
            proc.communicate(input=prompt, timeout=timeout)
            return proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return -9


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def bump_attempts(name):
    with _state_lock:
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        st[name] = st.get(name, 0) + 1
        STATE.write_text(json.dumps(st))
        return st[name]


def load_state():
    with _state_lock:
        return json.loads(STATE.read_text()) if STATE.exists() else {}


def parse_output(text, ids):
    rows = {}
    for line in text.splitlines():
        line = line.strip().strip("`")
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(r.get("id"), int) and r["id"] in ids
                and r.get("component") in COMP and r.get("quality") in QUAL
                and isinstance(r.get("severity"), int) and 0 <= r["severity"] <= 3):
            rows[r["id"]] = {"review_id": r["id"], "component": r["component"],
                             "quality": r["quality"], "severity": r["severity"]}
    return rows


def process(bf: Path):
    """-> ('done'|'accepted'|'retry'|'cli_error', batch_name)"""
    name = bf.stem
    pred = PREDS / f"{name}.jsonl"
    if pred.exists():
        return "done", name
    text = bf.read_text()
    ids = {int(x) for x in re.findall(r"^\[(\d+)\]", text, re.M)}
    raw_path = RAW / f"{name}.txt"
    rc = run_claude(GUIDE + "\n\nREVIEWS:\n" + text, raw_path)
    if rc != 0:
        return "cli_error", f"{name} (rc={rc})"
    rows = parse_output(raw_path.read_text(), ids)
    attempts = bump_attempts(name)
    if len(rows) >= ACCEPT_FRAC * len(ids) or (attempts >= MAX_ATTEMPTS and rows):
        pred.write_text("\n".join(json.dumps(r) for r in rows.values()) + "\n")
        miss = ids - set(rows)
        if miss:
            with open(MISSING, "a") as f:
                f.write("\n".join(map(str, sorted(miss))) + "\n")
        return "accepted", f"{name} ({len(rows)}/{len(ids)})"
    return "retry", f"{name} ({len(rows)}/{len(ids)} valid, attempt {attempts})"


def pending_batches():
    st = load_state()
    out = []
    for bf in sorted(QUEUE.glob("batch_*.txt")):
        if (PREDS / f"{bf.stem}.jsonl").exists():
            continue
        if st.get(bf.stem, 0) >= MAX_ATTEMPTS:
            continue  # окончательно мусорные ответы — пропуск (в missing не попали, добьём позже)
        out.append(bf)
    return out


def main():
    sleep_cycles = 0
    log(f"старт: всего батчей {len(list(QUEUE.glob('batch_*.txt')))}, к обработке {len(pending_batches())}")
    while True:
        if STOP.exists():
            log("найден STOP — выходим")
            break
        todo = pending_batches()
        if not todo:
            log("очередь пуста — всё размечено")
            break
        chunk = todo[: WORKERS * 3]
        results = []
        with ThreadPoolExecutor(WORKERS) as pool:
            futs = [pool.submit(process, bf) for bf in chunk]
            for f in as_completed(futs):
                status, info = f.result()
                results.append(status)
                log(f"{status}: {info}")
        n_done = len(list(PREDS.glob("*.jsonl")))
        log(f"прогресс: {n_done}/{len(list(QUEUE.glob('batch_*.txt')))} батчей готово")
        if results and all(s == "cli_error" for s in results):
            exhausted = False
            while True:  # спим и пробуем дешёвой пробой, пока лимит не отпустит
                sleep_cycles += 1
                if sleep_cycles > MAX_SLEEP_CYCLES:
                    log("превышен лимит циклов сна — выходим (перезапусти позже, прогресс сохранён)")
                    exhausted = True
                    break
                log(f"похоже на лимит — сплю {SLEEP_ON_LIMIT // 60} мин ({sleep_cycles}/{MAX_SLEEP_CYCLES})")
                time.sleep(SLEEP_ON_LIMIT)
                if STOP.exists():
                    break
                if run_claude("Reply with: ok", RAW / "probe.txt", timeout=180) == 0:
                    log("проба прошла — продолжаем")
                    break
            if exhausted:
                break
        else:
            sleep_cycles = 0
    log("драйвер завершён")


if __name__ == "__main__":
    main()
