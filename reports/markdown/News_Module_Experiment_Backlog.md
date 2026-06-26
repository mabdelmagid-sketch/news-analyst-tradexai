# News Analyst Module - Improvement Backlog

This backlog is designed for weekly progress updates while improving prediction quality and explanation quality.

## Experiment 1: Confidence Calibration

- Goal: Improve decision reliability and separate strong from weak signals.
- What to try:
  - Apply temperature scaling on validation logits.
  - Sweep confidence thresholds (0.50 to 0.65).
  - Compare accuracy vs coverage.
- Success criteria:
  - +5% absolute accuracy on covered samples.
  - Maintain coverage above 65%.

## Experiment 2: Low-Confidence Handling (HOLD/REVIEW)

- Goal: Avoid forced wrong decisions when model confidence is weak.
- What to try:
  - Introduce third action: HOLD/REVIEW when confidence < threshold.
  - Evaluate practical precision on actionable (non-HOLD) predictions.
- Success criteria:
  - Actionable precision >= 75%.
  - HOLD ratio <= 30%.

## Experiment 3: News Recency Ablation

- Goal: Improve signal quality by emphasizing recent information.
- What to try:
  - Fixed windows: 7d, 14d, 30d.
  - Exponential time decay weighting.
  - Compare with no recency weighting.
- Success criteria:
  - Best variant beats baseline by >= 3% accuracy.

## Experiment 4: Entity-Relevance Filtering

- Goal: Remove noise from sentences not directly about the target company.
- What to try:
  - Keep only sentences that contain company aliases/ticker.
  - Keep contextual neighbors (+/- 1 sentence) around matched lines.
- Success criteria:
  - Reduce irrelevant rationale sentences by >= 25%.
  - Keep or improve prediction accuracy.

## Experiment 5: XAI Stability and Plausibility Alignment

- Goal: Improve trust in generated rationales.
- What to try:
  - Perturbation test: drop one non-critical sentence and re-run explanation.
  - Track rationale overlap (semantic similarity).
  - Minimize keyword-vs-LLM plausibility gap.
- Success criteria:
  - Stability score >= 0.70.
  - Average plausibility gap <= 0.20.

## Suggested Weekly Reporting Template

1. Baseline metrics (accuracy, confidence, plausibility, gap).
2. Experiments executed this week.
3. Before vs after table.
4. Failure cases and lessons learned.
5. Next experiment priority.
