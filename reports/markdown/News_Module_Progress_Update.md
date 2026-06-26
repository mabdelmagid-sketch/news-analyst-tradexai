# News Analyst Module - Progress Update

## 1. Current Snapshot

- Samples analyzed: 20
- Prediction accuracy: 60.00%
- Average confidence: 0.5419
- Low-confidence samples (<0.55): 13 (65.00%)
- Low-confidence accuracy: 61.54%
- BUY prediction ratio: 60.00%
- DON'T BUY prediction ratio: 40.00%

## 2. Confidence vs Coverage

| Threshold | Coverage | Accuracy on Covered Set |
|---|---:|---:|
| >= 0.50 | 20 (100.00%) | 60.00% |
| >= 0.52 | 17 (85.00%) | 58.82% |
| >= 0.55 | 7 (35.00%) | 57.14% |
| >= 0.58 | 1 (5.00%) | 0.00% |
| >= 0.60 | 1 (5.00%) | 0.00% |

## 3. XAI Approach Ranking (from current comparison file)

| Rank | Approach | Plausibility Score | Plausibility Rate | Success Rate |
|---:|---|---:|---:|---:|
| 1 | All Layers Attention | 85.00% | 100.00% | 100.00% |
| 2 | Attention-Based (Last Layer) | 84.00% | 100.00% | 100.00% |
| 3 | Integrated Gradients | 80.00% | 100.00% | 100.00% |
| 4 | Attention Rollout | 74.00% | 80.00% | 100.00% |
| 5 | Gradient × Input | 73.00% | 80.00% | 100.00% |

## 4. Plausibility Agreement

- LLM plausibility rows: 20
- Avg keyword plausibility: 0.7917
- Avg normalized LLM score: 0.7375
- Avg score gap: 0.2875
- High-gap samples (>=0.35): 5

## 5. Prioritized Experiment Backlog

1. Confidence Calibration + Decision Threshold Sweep: fit temperature scaling, then evaluate thresholds and report accuracy/coverage trade-off.
2. Low-Confidence Handling: add a HOLD/REVIEW gate when confidence < 0.55 and compare with forced BUY/DON'T BUY decisions.
3. News Recency Weighting Ablation: test 7d/14d/30d windows and exponential time decay on sentiment aggregation before final prediction.
4. Entity-Relevance Filter: keep only sentences that mention target company aliases/tickers to reduce off-topic sentiment leakage.
5. Plausibility Alignment Improvement: retrain or re-rank explanations to minimize keyword-vs-LLM plausibility gap, targeting avg gap <= 0.20.
6. XAI Stability Test: perturb input by dropping one non-critical sentence and measure whether top rationale sentence remains semantically consistent.

## 6. Suggested Success Targets (Next Iteration)

- Raise prediction accuracy from current baseline to >= 70%.
- Reduce low-confidence share to <= 35% of samples.
- Keep top XAI plausibility score >= 85% while improving stability.
- Reduce average keyword-vs-LLM plausibility gap to <= 0.20.
