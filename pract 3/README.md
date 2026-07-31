# Анализ потока отзывов для локализации проблем в архитектуре и качестве ПО

Практика №3 (ТЗ: `TZ_3_analiz_kommentariev.pdf`). Классификация англоязычных отзывов на мобильные
приложения по трём осям — **компонент архитектуры × характеристика качества ISO/IEC 25010 ×
серьёзность** — и построение **карты сигналов**: ключевое слово → (компонент, качество, вес).

## Результаты кратко

- Корпус: [sealuzh/app_reviews](https://huggingface.co/datasets/sealuzh/app_reviews) — 288k отзывов
  на 395 опенсорсных приложений F-Droid; после очистки 133 177.
- Разметка: gold 300 отзывов (Claude, вручную) + массовая LLM-разметка 27k (Claude Haiku,
  промпт откалиброван за 7 итераций; согласие с gold κ=0.75/0.84/0.89 при ансамбле из 3 прогонов).
- Сравнение моделей (каппа на gold-бенчмарке, component / quality / severity):

| Модель | component κ | quality κ | severity κq |
|---|---|---|---|
| TF-IDF + LogReg/SVC | 0.594 | 0.652 | 0.806 |
| DeBERTa-v3-base | 0.741 | 0.779 | 0.853 |
| **DeBERTa-v3-large (финальная)** | **0.749** | **0.806** | **0.878** |
| LLM-ансамбль (3×Haiku, majority) | 0.754 | 0.839 | 0.887 |

- Карта сигналов: `data/signal_map/SIGNAL_MAP.md` (6982 значимых терма в 25 ячейках, Fightin' Words).
- Валидация: `data/signal_map/VALIDATION.md` — топ-сигналы против реальных GitHub issues приложений.

## Структура

```
TAXONOMY.md              — схема разметки (2 оси + severity, правила спорных случаев)
KAPPA_REPORT.md          — калибровка LLM-разметчика: 7 итераций промпта, каппы, ансамбль
data/raw/                — исходный корпус (parquet)
data/gold/               — gold-датасет 300 + бенчи разметчиков (Yandex, Haiku, ансамбль)
data/mass/               — массовая разметка 27k, чистый корпус 133k, предсказания BERT
data/signal_map/         — карта сигналов + валидация
scripts/                 — весь пайплайн (см. порядок ниже)
notebooks/               — обучение BERT в Colab (v1 DistilBERT ... v4 DeBERTa-large) + инференс
```

## Воспроизведение (порядок)

```bash
python3 -m venv .venv && ./.venv/bin/pip install pandas pyarrow scikit-learn requests python-dotenv tabulate
# 1. данные и gold
./.venv/bin/python scripts/eda.py                      # скачанный parquet -> обзор
./.venv/bin/python scripts/make_gold_sample.py         # стратифицированная выборка 300
# (gold размечен вручную: data/gold/labels/*.jsonl -> build_gold.py)
./.venv/bin/python scripts/build_gold.py
# 2. калибровка LLM-разметчика (нужен ключ Yandex в .env или Claude Code для Haiku)
./.venv/bin/python scripts/run_iteration.py v6_portability_fix
./.venv/bin/python scripts/score_haiku.py haiku_v6      # бенч Haiku-субагентов
./.venv/bin/python scripts/majority_vote.py ...         # ансамбль
# 3. массовая разметка 27k (автономный драйвер поверх claude CLI)
./.venv/bin/python scripts/mass_select.py
./.venv/bin/python scripts/mass_driver.py
./.venv/bin/python scripts/build_mass_dataset.py
# 4. модели
./.venv/bin/python scripts/baseline_tfidf.py            # бейзлайн локально
# notebooks/train_bert_v4_large_resumable.ipynb          # DeBERTa-large в Colab (T4)
# notebooks/inference_full_corpus_colab.ipynb            # инференс по 133k
# 5. карта сигналов и валидация
./.venv/bin/python scripts/build_inference_corpus.py
./.venv/bin/python scripts/signal_map.py
./.venv/bin/python scripts/validate_signals.py
# доп. анализ: scripts/merge_analysis.py (что даёт огрубление классов)
```

Секреты (`.env` с ключами API) в репозиторий не входят.
