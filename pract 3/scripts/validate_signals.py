"""Валидация карты сигналов: топ-сигналы проблемных ячеек конкретного приложения
ищем в его реальном GitHub issue-трекере (число issues + примеры заголовков).
GitHub search API без токена: 10 запросов/мин -> пауза 7с между запросами.
"""
import time
from pathlib import Path

import pandas as pd
import requests

APPS = {
    "org.telegram.messenger": "DrKLO/Telegram",
    "org.ppsspp.ppsspp": "hrydgard/ppsspp",
    "org.wordpress.android": "wordpress-mobile/WordPress-Android",
    "com.frostwire.android": "frostwire/frostwire",
}
TERMS_PER_CELL = 4
CELLS_PER_APP = 2

corpus = pd.read_csv("data/mass/corpus_full_clean.csv")
pred = pd.read_csv("data/mass/predictions_full.csv")
df = corpus.merge(pred, on="review_id")
prob = df[(df.component != "none") & (df.quality != "none")]
sig = pd.read_csv("data/signal_map/signal_map_full.csv")

def gh_search(repo, term):
    url = "https://api.github.com/search/issues"
    q = f'repo:{repo} type:issue "{term}"'
    for attempt in range(3):
        r = requests.get(url, params={"q": q, "per_page": 2}, timeout=30,
                         headers={"Accept": "application/vnd.github+json"})
        if r.status_code == 200:
            j = r.json()
            return j["total_count"], [it["title"] for it in j.get("items", [])]
        time.sleep(65)  # rate limit — ждём окно
    return None, []

md = ["# Валидация карты сигналов на реальных GitHub issues\n",
      "Для каждого приложения: топ-ячейки проблем по нашим предсказаниям, топ-сигналы этих ячеек\n"
      "из карты, и сколько issues в реальном трекере приложения содержат этот терм (+ примеры).\n"]
for pkg, repo in APPS.items():
    sub = prob[prob.package_name == pkg]
    cells = (sub.groupby(["component", "quality"]).size()
                .sort_values(ascending=False).head(CELLS_PER_APP))
    md.append(f"## {pkg}  (репозиторий: {repo}, проблемных отзывов: {len(sub)})\n")
    for (comp, qual), n in cells.items():
        terms = (sig[(sig.component == comp) & (sig.quality == qual)]
                 .sort_values("z", ascending=False).term.head(TERMS_PER_CELL).tolist())
        md.append(f"### Ячейка {comp} × {qual} ({n} отзывов). Сигналы: {', '.join(terms)}\n")
        md.append("| сигнал | issues в трекере | пример заголовка issue |\n|---|---|---|")
        for t in terms:
            cnt, titles = gh_search(repo, t)
            ex = titles[0].replace("|", "/")[:90] if titles else "—"
            md.append(f"| {t} | {cnt if cnt is not None else 'н/д'} | {ex} |")
            print(f"{pkg} [{comp}x{qual}] '{t}': {cnt}")
            time.sleep(7)
        md.append("")

Path("data/signal_map/VALIDATION.md").write_text("\n".join(md))
print("-> data/signal_map/VALIDATION.md")
