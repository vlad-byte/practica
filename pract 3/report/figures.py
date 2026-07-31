"""Фигуры для PDF-отчёта. Палитра — валидированная (dataviz): цвет закреплён за осью
разметки во всех графиках: component=синий, quality=аква, severity=жёлтый.
Жёлтый и аква ниже 3:1 на светлой поверхности -> везде прямые подписи значений."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C_COMP, C_QUAL, C_SEV = "#2a78d6", "#1baf7a", "#eda100"
INK, MUTED, GRID, BASE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
       "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

mpl.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": INK,
    "axes.edgecolor": BASE, "axes.labelcolor": MUTED, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 200,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)


def style(ax, ygrid=True):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ── 1. Калибровка разметчика: каппа по итерациям ────────────────────────────
iters = ["v1\nzero-shot", "v2\n+few-shot", "v3\n+rationale", "v4\n+reasoning",
         "v5\n+правила", "v6\n+portability", "Haiku\nv6", "Haiku\nансамбль×3"]
comp = [0.625, 0.644, 0.658, 0.654, 0.653, 0.658, 0.697, 0.754]
qual = [0.625, 0.689, 0.710, 0.710, 0.738, 0.767, 0.821, 0.839]
sev = [0.855, 0.870, 0.864, 0.858, 0.850, 0.846, 0.879, 0.887]

fig, ax = plt.subplots(figsize=(6.3, 3.0), constrained_layout=True)
x = np.arange(len(iters))
for y, c, name in [(comp, C_COMP, "component"), (qual, C_QUAL, "quality"), (sev, C_SEV, "severity (κ квадр.)")]:
    ax.plot(x, y, color=c, linewidth=2, marker="o", markersize=4.5, label=name)
    ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                color=INK, fontsize=8.5, va="center")
ax.axvline(5.5, color=GRID, linewidth=0.8, linestyle=(0, (4, 3)))
ax.text(2.7, 0.60, "YandexGPT-lite", color=MUTED, fontsize=8, ha="center")
ax.text(6.5, 0.60, "Claude Haiku", color=MUTED, fontsize=8, ha="center")
ax.set_xticks(x, iters, fontsize=7.5)
ax.set_ylim(0.58, 0.92)
ax.set_ylabel("каппа Коэна (согласие с gold)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3, fontsize=8)
style(ax)
fig.savefig(FIG / "calibration.pdf")

# ── 2. Лестница моделей: gold-каппа ─────────────────────────────────────────
models = ["TF-IDF +\nLogReg/SVC", "DeBERTa-v3\nbase", "DeBERTa-v3\nlarge (финал)", "LLM-ансамбль\n3×Haiku"]
data = {"component": ([0.594, 0.741, 0.749, 0.754], C_COMP),
        "quality": ([0.652, 0.779, 0.806, 0.839], C_QUAL),
        "severity (κ квадр.)": ([0.806, 0.853, 0.878, 0.887], C_SEV)}

fig, ax = plt.subplots(figsize=(6.3, 3.0), constrained_layout=True)
x = np.arange(len(models))
w = 0.26
for i, (name, (vals, c)) in enumerate(data.items()):
    b = ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=c, label=name, zorder=3)
    for r, v in zip(b, vals):
        ax.annotate(f"{v:.2f}", (r.get_x() + r.get_width() / 2, v), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x, models, fontsize=8.5)
ax.set_ylim(0, 1.0)
ax.set_ylabel("каппа на gold-бенчмарке (279)")
ax.legend(frameon=False, loc="upper left", fontsize=8, ncols=3)
style(ax)
fig.savefig(FIG / "model_ladder.pdf")

# ── 3. Кривые обучения DeBERTa-large (v4) ───────────────────────────────────
ep = [1, 2, 3, 4, 5]
f1c = [0.686, 0.733, 0.748, 0.747, 0.747]
f1q = [0.776, 0.790, 0.806, 0.807, 0.805]
loss = [3.847, 2.491, 2.137, 1.921, 1.790]

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), constrained_layout=True)
ax = axes[0]
ax.plot(ep, loss, color=MUTED, linewidth=2, marker="o", markersize=4)
ax.set_title("Train loss", fontsize=9, color=INK)
ax.set_xlabel("эпоха")
ax.set_xticks(ep)
style(ax)
ax = axes[1]
for y, c, name in [(f1c, C_COMP, "component"), (f1q, C_QUAL, "quality")]:
    ax.plot(ep, y, color=c, linewidth=2, marker="o", markersize=4, label=name)
    ax.annotate(f"{max(y):.3f}", (ep[np.argmax(y)], max(y)), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=8, color=INK)
best = 4
ax.axvline(best, color=GRID, linewidth=0.8, linestyle=(0, (4, 3)))
ax.text(best, 0.685, "лучший\nчекпоинт", color=MUTED, fontsize=7.5, ha="center", va="bottom")
ax.set_title("Validation macro-F1", fontsize=9, color=INK)
ax.set_xlabel("эпоха")
ax.set_xticks(ep)
ax.set_ylim(0.68, 0.83)
ax.legend(frameon=False, fontsize=8, loc="upper left")
style(ax)
fig.savefig(FIG / "training.pdf")

# ── 4. Тепловая карта ячеек «компонент × качество» ─────────────────────────
cells = pd.read_csv("data/signal_map/cell_counts.csv")
pv = cells.pivot(index="component", columns="quality", values="n_reviews").fillna(0)
comp_order = ["logic", "system", "ui", "network", "data", "auth"]
qual_order = ["functional", "reliability", "performance", "usability", "portability", "security"]
pv = pv.reindex(index=comp_order, columns=qual_order)

fig, ax = plt.subplots(figsize=(6.3, 3.2), constrained_layout=True)
vals = pv.values
logv = np.log1p(vals)
cmap = mpl.colors.LinearSegmentedColormap.from_list("seq", SEQ)
ax.imshow(logv, cmap=cmap, aspect="auto")
for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        v = int(vals[i, j])
        frac = logv[i, j] / logv.max()
        ax.text(j, i, f"{v:,}".replace(",", " "), ha="center", va="center",
                fontsize=8, color="#ffffff" if frac > 0.62 else INK)
ax.set_xticks(range(len(qual_order)), qual_order, fontsize=8.5)
ax.set_yticks(range(len(comp_order)), comp_order, fontsize=8.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(FIG / "heatmap.pdf")

# ── 5. Топ-сигналы двух контрастных ячеек ──────────────────────────────────
sig = pd.read_csv("data/signal_map/signal_map_full.csv")

def top_terms(compo, quali, k=8):
    g = sig[(sig.component == compo) & (sig.quality == quali)].nlargest(k, "z")
    return g.term.tolist()[::-1], g.z.tolist()[::-1], g.mean_severity.tolist()[::-1]

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8), constrained_layout=True)
for ax, (compo, quali) in zip(axes, [("auth", "reliability"), ("auth", "functional")]):
    terms, zs, sevs = top_terms(compo, quali)
    bars = ax.barh(terms, zs, color="#5598e7", height=0.62, zorder=3)
    for b, z, s in zip(bars, zs, sevs):
        ax.annotate(f"z={z:.0f} · sev {s:.1f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.2, color=INK)
    ax.set_title(f"{compo} × {quali}", fontsize=9, color=INK)
    ax.set_xlim(0, max(zs) * 1.45)
    ax.tick_params(axis="y", labelsize=8)
    style(ax, ygrid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
fig.savefig(FIG / "signals_contrast.pdf")
print("figures ->", FIG)
