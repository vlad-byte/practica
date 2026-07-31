"""Что будет с метриками, если объединить классы: пересчёт по confusion-матрицам
DeBERTa-v3-large (валидация 15%, прогон v3)."""
import numpy as np

def collapse(cm, labels, groups):
    """groups: {new_name: [old names]}; классы вне groups остаются как есть."""
    mapping = {}
    for new, olds in groups.items():
        for o in olds: mapping[o] = new
    new_labels = []
    for l in labels:
        t = mapping.get(l, l)
        if t not in new_labels: new_labels.append(t)
    idx = {l: new_labels.index(mapping.get(l, l)) for l in labels}
    m = np.zeros((len(new_labels), len(new_labels)), dtype=int)
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            m[idx[li], idx[lj]] += cm[i, j]
    return m, new_labels

def metrics(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
    return cm.trace() / cm.sum(), f1.mean()

COMP = ["ui", "logic", "data", "network", "auth", "system", "none"]
CM_COMP = np.array([
    [365, 55, 2, 0, 4, 16, 14],
    [121, 898, 38, 66, 21, 66, 62],
    [1, 39, 165, 12, 5, 3, 1],
    [2, 45, 11, 198, 5, 21, 3],
    [0, 4, 1, 5, 75, 6, 3],
    [37, 53, 13, 26, 8, 638, 37],
    [30, 88, 7, 14, 1, 76, 686],
])
QUAL = ["functional", "reliability", "performance", "usability", "security", "portability", "none"]
CM_QUAL = np.array([
    [642, 89, 10, 56, 5, 15, 22],
    [96, 1250, 31, 37, 10, 70, 15],
    [2, 11, 243, 4, 2, 2, 3],
    [43, 27, 1, 234, 1, 3, 19],
    [0, 1, 1, 2, 90, 0, 5],
    [11, 33, 3, 5, 0, 302, 2],
    [34, 30, 7, 31, 9, 7, 531],
])

scenarios_comp = {
    "как есть (7 классов)": {},
    "ui+logic": {"app": ["ui", "logic"]},
    "data+logic": {"logic_data": ["data", "logic"]},
    "network+data": {"data_net": ["network", "data"]},
    "ui+logic, network+data (5 кл.)": {"app": ["ui", "logic"], "data_net": ["network", "data"]},
}
scenarios_qual = {
    "как есть (7 классов)": {},
    "functional+usability": {"func_usab": ["functional", "usability"]},
    "reliability+portability": {"rel_port": ["reliability", "portability"]},
}

for title, cm, labels, scen in [("COMPONENT", CM_COMP, COMP, scenarios_comp),
                                 ("QUALITY", CM_QUAL, QUAL, scenarios_qual)]:
    print(f"=== {title} ===")
    for name, groups in scen.items():
        m, nl = collapse(cm, labels, groups)
        acc, mf1 = metrics(m)
        print(f"  {name:35s} acc={acc:.3f}  macroF1={mf1:.3f}  ({len(nl)} классов)")
    print()
