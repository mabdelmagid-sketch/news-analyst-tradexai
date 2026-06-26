# XAI Threshold-Based Faithfulness — G×I, IG, GradCAM

**Rows:** 93  |  **Methods:** G×I, IG, GradCAM (independent scoring only)

For each method, sentences are selected by threshold on their normalised score
rather than always taking the top-3.

| Threshold | Rule |
|-----------|------|
| **top-3 (baseline)** | Always the 3 highest-scoring sentences |
| **mean** | All sentences scoring >= mean of all sentence scores |
| **mean+0.5s** | All sentences scoring >= mean + 0.5 × std |
| **mean+1.0s** | All sentences scoring >= mean + 1.0 × std (strictest) |

---

## 1. Average Number of Sentences Selected

| Method | top-3 | mean | mean+0.5s | mean+1.0s |
|--------|-------|------|-----------|-----------|
| G×I | 3.0 | 3.2 | 2.1 | 1.4 |
| IG | 3.0 | 3.5 | 2.2 | 1.4 |
| GradCAM | 3.0 | 6.9 | 6.9 | 6.9 |

---

## 2. Comprehensiveness: Threshold vs Top-3

Higher = removing selected sentences hurts model confidence more.

| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |
|--------|-----------------|------|-----------|-----------|------|
| G×I | -0.0102 | -0.0039 | -0.0030 | -0.0021 | **mean+1.0s** |
| IG | -0.0078 | -0.0053 | -0.0052 | -0.0032 | **mean+1.0s** |
| GradCAM | -0.0073 | -0.0465 | -0.0465 | -0.0465 | **top-3** |

## 3. Sufficiency: Threshold vs Top-3

Closer to 0 = selected sentences alone reproduce full-article prediction better.

| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |
|--------|-----------------|------|-----------|-----------|------|
| G×I | -0.0023 | -0.0105 | -0.0077 | -0.0095 | **top-3** (|0.0023|) |
| IG | -0.0071 | -0.0073 | -0.0035 | -0.0058 | **mean+0.5s** (|0.0035|) |
| GradCAM | -0.0107 | +0.0000 | +0.0000 | +0.0000 | **mean** (|0.0000|) |

## 4. Feature Removal: Threshold vs Top-3

Higher = larger absolute confidence change when sentences are removed.

| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |
|--------|-----------------|------|-----------|-----------|------|
| G×I | 0.0294 | 0.0291 | 0.0262 | 0.0225 | **top-3** |
| IG | 0.0298 | 0.0318 | 0.0260 | 0.0216 | **mean** |
| GradCAM | 0.0294 | 0.0465 | 0.0465 | 0.0465 | **mean** |

---

## 5. Full Summary Table (all metrics, all thresholds)

| Method | Threshold | Avg N sents | Comp | Suff | FR |
|--------|-----------|-------------|------|------|----|
| G×I | top-3 (baseline) | 3.0 | -0.0102 | -0.0023 | 0.0294 |
| G×I | mean | 3.2 | -0.0039 | -0.0105 | 0.0291 |
| G×I | mean+0.5s | 2.1 | -0.0030 | -0.0077 | 0.0262 |
| G×I | mean+1.0s | 1.4 | -0.0021 | -0.0095 | 0.0225 |
| | | | | | |
| IG | top-3 (baseline) | 3.0 | -0.0078 | -0.0071 | 0.0298 |
| IG | mean | 3.5 | -0.0053 | -0.0073 | 0.0318 |
| IG | mean+0.5s | 2.2 | -0.0052 | -0.0035 | 0.0260 |
| IG | mean+1.0s | 1.4 | -0.0032 | -0.0058 | 0.0216 |
| | | | | | |
| GradCAM | top-3 (baseline) | 3.0 | -0.0073 | -0.0107 | 0.0294 |
| GradCAM | mean | 6.9 | -0.0465 | +0.0000 | 0.0465 |
| GradCAM | mean+0.5s | 6.9 | -0.0465 | +0.0000 | 0.0465 |
| GradCAM | mean+1.0s | 6.9 | -0.0465 | +0.0000 | 0.0465 |
| | | | | | |

---

## 6. Comprehensiveness Distribution by Threshold

% of rows where comprehensiveness > 0 (removing selected sentences hurts the model).

| Method | Threshold | % Comp > 0 | % Comp > 0.05 | % Comp > 0.10 |
|--------|-----------|------------|---------------|---------------|
| G×I | top-3 | 46.2% | 3.2% | 1.1% |
| G×I | mean | 46.2% | 7.5% | 1.1% |
| G×I | mean+0.5s | 46.2% | 7.5% | 1.1% |
| G×I | mean+1.0s | 52.7% | 6.5% | 1.1% |
| | | | | | |
| IG | top-3 | 47.3% | 4.3% | 1.1% |
| IG | mean | 46.2% | 9.7% | 1.1% |
| IG | mean+0.5s | 44.1% | 4.3% | 1.1% |
| IG | mean+1.0s | 46.2% | 4.3% | 1.1% |
| | | | | | |
| GradCAM | top-3 | 46.2% | 6.5% | 1.1% |
| GradCAM | mean | 0.0% | 0.0% | 0.0% |
| GradCAM | mean+0.5s | 0.0% | 0.0% | 0.0% |
| GradCAM | mean+1.0s | 0.0% | 0.0% | 0.0% |
| | | | | | |