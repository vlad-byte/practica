"""Собирает промпт v7 для Haiku: decision-процедура + правила v5/v6 + few-shot + синтетические
примеры на спутываемые пары (data/logic, ui/logic, none/logic). Синтетика — чтобы не загрязнять eval."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "scripts")
from taxonomy_prompt import TAXONOMY_TABLE, OUTPUT_INSTRUCTIONS, build_fewshot_block
from run_iteration import EXTRA_RULES_V5

DECISION = """\
DECISION PROCEDURE — apply these steps IN ORDER to every review:

Step 1 (none-gate). Does the review contain ANY concrete complaint, defect, gap, or requested
capability? Praise with a caveat ("great app but X") counts as YES — label by X.
If NO -> component=none, quality=none, severity=0 and stop.

Step 2 (quality). Ask in this order, take the first match:
  a. Is the failure tied to a specific device model or OS version? -> portability
  b. Did an attempted action fail, error out, hang, crash, or regress ("used to work")? -> reliability
  c. Is it about speed, lag, battery, memory, data usage? -> performance
  d. Is it about privacy, permissions, ads/tracking, offensive or unsafe content? -> security
  e. Is a capability missing, incomplete, or producing a WRONG result? -> functional
  f. Does the capability exist and work, but is confusing or awkward to use? -> usability

Step 3 (component). WHERE does the problem live? Tie-breaks for common confusions:
  - Operations on user data/files (save, export, import, sync, backup, move, encrypt) -> data,
    even though they are "functions".
  - Anything about how information is DISPLAYED or controls are rendered/arranged -> ui,
    even if the underlying feature works.
  - A feature's behavior/result being wrong, missing, or absent -> logic.
  - If the crash/failure location cannot be determined from the text -> none.

Step 4 (severity). 0 only with none/none; 1 = annoying but usable; 2 = a feature/scenario broken
or strongly interferes; 3 = app unusable (won't start/install, constant crashes, data loss)."""

SYNTH = """\
Additional examples for commonly confused cases (synthetic):

Review: "Export to PDF always fails with an error"
-> component=data, quality=reliability, severity=2
Why: file export is a data operation that errors out — data, not logic.

Review: "It takes forever to move photos between albums"
-> component=data, quality=performance, severity=1
Why: slow file operation — data component, performance quality.

Review: "The progress bar shows 100% while the download is clearly still running"
-> component=ui, quality=functional, severity=1
Why: the display is wrong while the underlying download works — ui, not network.

Review: "Five stars, works perfectly! Would be nice to filter results by date though"
-> component=logic, quality=functional, severity=1
Why: praise with a caveat — label by the concrete gap (missing filter), NOT none/none.

Review: "I have to log in again every time I open the app, it never remembers my session"
-> component=auth, quality=reliability, severity=2
Why: session persistence failure — auth component.

Review: "Since the last update the widget just shows a blank square"
-> component=ui, quality=reliability, severity=2
Why: rendering broke after an update — ui regression."""

gold = pd.read_csv("data/gold/gold_300_labeled.csv")
guide = "\n\n".join([
    OUTPUT_INSTRUCTIONS, DECISION, TAXONOMY_TABLE,
    "Additional rules learned from error analysis:\n" + EXTRA_RULES_V5,
    build_fewshot_block(gold, with_rationale=True), SYNTH,
])
out = Path("data/gold/haiku_bench/v7")
out.mkdir(exist_ok=True)
(out / "guide_v7.txt").write_text(guide)
print("guide_v7.txt:", len(guide), "chars")
