# Task: classify app reviews

1. Read `classification_guide.txt` in this directory — it contains the full taxonomy, disambiguation rules and worked examples. Follow it exactly.
2. Read your assigned batch file (`batch_NN.txt`). Each line is `[gold_id] review text`.
3. Classify EVERY review in the batch. Work carefully review-by-review; apply the disambiguation rules (7-10) — they override intuition.
4. Write your output to `pred_NN.jsonl` (same directory, NN = your batch number) using the Write tool. One JSON object per line, exactly this shape:
   `{"gold_id": <int>, "component": "<label>", "quality": "<label>", "severity": <0-3>}`
   - component: one of ui|logic|data|network|auth|system|none
   - quality: one of functional|reliability|performance|usability|security|portability|none
   - severity: integer 0-3
5. Every gold_id from the batch must appear exactly once in the output. No other text in the file.
6. Your final reply message must be only: `done: <N> labels written`.
