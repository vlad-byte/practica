"""Таксономия, few-shot примеры и сборка системных промптов для разметки YandexGPT."""
import pandas as pd

COMPONENTS = ["ui", "logic", "data", "network", "auth", "system", "none"]
QUALITIES = ["functional", "reliability", "performance", "usability", "security", "portability", "none"]

TAXONOMY_TABLE = """\
AXIS 1 — component (WHERE in the architecture the problem is):
- ui: screens, layout, themes, buttons, navigation, widgets, gestures.
- logic: core business logic/features — what the app does or fails to do, wrong results, missing core features.
- data: local storage, database, files, backup, import/export, sync between devices, data loss.
- network: connection to servers, upload/download, offline mode, third-party integrations, streaming.
- auth: login, registration, passwords, tokens, account profile, account-level permissions.
- system: install, updates, OS permissions, battery, memory, device/OS compatibility, system-level notifications.
- none: praise, generic text, spam, or the component cannot be determined from the text.

AXIS 2 — quality (WHAT KIND of problem, ISO/IEC 25010):
- functional: a feature is missing, incomplete, gives a wrong result, or is a feature request.
- reliability: crashes, freezes, glitches, data loss, instability.
- performance: slow, laggy, drains battery/memory/data.
- usability: confusing, unintuitive, hard to find something, ugly.
- security: privacy, excessive permissions, leaks, tracking ads, suspicious behavior, offensive/harmful content moderation.
- portability: does not install/work on a specific device/OS version, incompatible with other software.
- none: the review does not describe a quality problem.

severity (0-3):
- 0: not a problem (praise / neutral text / feature request with no pain) — use ONLY together with component=none AND quality=none.
- 1: minor annoyance, app still usable.
- 2: significant — a feature or scenario does not work / strongly interferes with use.
- 3: critical — app is unusable: won't start, crashes constantly, loses data, or suspected harm.

Disambiguation rules:
1. Pick ONE dominant problem per axis (if several, the most serious/detailed one).
2. A feature request maps to component=logic (or the relevant component) with quality=functional; severity is usually 0-1.
3. A crash with no clue about WHERE it happens (e.g. "app crashes", "black screen") -> component=none, quality=reliability. Only assign a concrete component when the text names the trigger (e.g. "crashes when I open camera" -> logic/ui, contextually).
4. Praise with a caveat ("great app but X") -> label by X, not by the praise.
5. Non-English or meaningless text -> component=none, quality=none, severity=0.
6. Output component=none AND quality=none together ONLY for reviews with no problem at all (severity must be 0 in that case).
"""

OUTPUT_INSTRUCTIONS = """\
You are an expert annotator for a software-engineering research project that mines mobile app reviews.
Classify the given review strictly according to the taxonomy below along TWO axes plus a severity score.
Respond only with the requested structured JSON — no extra commentary outside the JSON fields.
"""

# gold_id -> curated few-shot examples covering both axes, including rare classes (auth, security, performance)
FEWSHOT_IDS = [2, 12, 3, 18, 6, 58, 21, 37, 148, 26, 268, 158, 22, 93, 125, 89, 68, 4, 116, 101, 10]


def build_fewshot_block(gold_df: pd.DataFrame, with_rationale: bool) -> str:
    lines = ["Examples:"]
    sub = gold_df[gold_df.gold_id.isin(FEWSHOT_IDS)].set_index("gold_id").loc[FEWSHOT_IDS]
    for gid, r in sub.iterrows():
        example = {
            "review": r["review"],
            "component": r["component"],
            "quality": r["quality"],
            "severity": int(r["severity"]),
        }
        line = f'Review: "{r["review"]}"\n-> component={r["component"]}, quality={r["quality"]}, severity={r["severity"]}'
        if with_rationale:
            line += f"\nWhy: {r['rationale']}"
        lines.append(line)
    return "\n\n".join(lines)


def build_system_prompt(gold_df: pd.DataFrame, *, use_fewshot: bool, use_rationale: bool, extra_rules: str = "") -> str:
    parts = [OUTPUT_INSTRUCTIONS, TAXONOMY_TABLE]
    if extra_rules:
        parts.append("Additional rules learned from error analysis:\n" + extra_rules)
    if use_fewshot:
        parts.append(build_fewshot_block(gold_df, with_rationale=use_rationale))
    return "\n\n".join(parts)


def eval_split(gold_df: pd.DataFrame) -> pd.DataFrame:
    """Gold reviews not used as few-shot examples — this is our fixed evaluation set."""
    return gold_df[~gold_df.gold_id.isin(FEWSHOT_IDS)].reset_index(drop=True)


REVIEW_SCHEMA_BASE = {
    "type": "object",
    "properties": {
        "component": {"type": "string", "enum": COMPONENTS},
        "quality": {"type": "string", "enum": QUALITIES},
        "severity": {"type": "integer", "enum": [0, 1, 2, 3]},
    },
    "required": ["component", "quality", "severity"],
}

REVIEW_SCHEMA_WITH_REASONING = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "One short sentence explaining the choice."},
        "component": {"type": "string", "enum": COMPONENTS},
        "quality": {"type": "string", "enum": QUALITIES},
        "severity": {"type": "integer", "enum": [0, 1, 2, 3]},
    },
    "required": ["reasoning", "component", "quality", "severity"],
}
