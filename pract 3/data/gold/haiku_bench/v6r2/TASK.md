# Task: classify app reviews

1. Read `classification_guide.txt` in this directory — taxonomy, taxonomy, rules and examples. Follow it exactly.
2. Read your assigned batch file (`batch_NN.txt`). Each line is `[gold_id] review text`.
3. Work in chunks of ~15 reviews to stay focused. For each review silently walk Steps 1-4, then record the label.
4. Write results to your assigned output file (same directory) with the Write tool. One JSON object per line:
   `{"gold_id": <int>, "component": "<label>", "quality": "<label>", "severity": <0-3>}`
5. Every gold_id must appear exactly once. Recount before finishing. No other text in the file.
6. Final reply: only `done: <N> labels written`.
