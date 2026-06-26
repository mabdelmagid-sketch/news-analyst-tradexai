# XAI Faithfulness Evaluation — 2025 Test Rows

**Rows:** 93  |  **Model:** FinBERT fine-tuned  |  **Date:** 2026-05-08

Metrics are computed on the **predicted-class probability** P(c).

| Metric | Formula | Ideal |
|--------|---------|-------|
| Comprehensiveness | P_full(c) - P_removed(c) | **High** (removing top-3 hurts confidence) |
| Sufficiency | P_full(c) - P_only(c) | **Low / near 0** (top-3 alone reproduce prediction) |
| Feature Removal | |P_full(c) - P_removed(c)| | **High** (top-3 sentences had strong impact) |

---

## 1. Average Faithfulness Scores per Method

| Method | Comprehensiveness | Sufficiency | Feature Removal | P_full avg | P_only avg | P_removed avg |
|--------|-------------------|-------------|-----------------|------------|------------|---------------|
| Attn | -0.0061 | -0.0105 | 0.0301 | 0.4535 | 0.4640 | 0.4596 |
| G×I | -0.0102 | -0.0023 | 0.0294 | 0.4535 | 0.4559 | 0.4637 |
| IG | -0.0078 | -0.0071 | 0.0298 | 0.4535 | 0.4607 | 0.4613 |
| GradCAM | -0.0073 | -0.0107 | 0.0294 | 0.4535 | 0.4642 | 0.4608 |
| Rollout | -0.0096 | -0.0058 | 0.0303 | 0.4535 | 0.4593 | 0.4631 |

> **Comprehensiveness > 0**: removing top-3 sentences lowers confidence in predicted class.
> **Comprehensiveness < 0**: removing them actually *raises* confidence — the sentences were noise.
> **Sufficiency near 0**: the top-3 sentences alone reproduce the same confidence as the full text.
> **Sufficiency >> 0**: top-3 sentences alone are much less confident than the full article.

---

## 2. Ranking by Each Metric

### Best Comprehensiveness (highest = most necessary features)

1. **Attn** — -0.0061
2. **GradCAM** — -0.0073
3. **IG** — -0.0078
4. **Rollout** — -0.0096
5. **G×I** — -0.0102

### Best Sufficiency (closest to 0 = sentences alone reproduce prediction)

1. **G×I** — -0.0023
2. **Rollout** — -0.0058
3. **IG** — -0.0071
4. **Attn** — -0.0105
5. **GradCAM** — -0.0107

### Best Feature Removal (highest = sentences had largest impact)

1. **Rollout** — 0.0303
2. **Attn** — 0.0301
3. **IG** — 0.0298
4. **GradCAM** — 0.0294
5. **G×I** — 0.0294

---

## 3. Distribution of Comprehensiveness Scores

How often is comprehensiveness positive (features were necessary)?

| Method | % Rows Comp > 0 | % Rows Comp > 0.05 | % Rows Comp > 0.10 | Avg | Std |
|--------|----------------|--------------------|--------------------|-----|-----|
| Attn | 47.3% | 8.6% | 0.0% | -0.0061 | 0.0420 |
| G×I | 46.2% | 3.2% | 1.1% | -0.0102 | 0.0409 |
| IG | 47.3% | 4.3% | 1.1% | -0.0078 | 0.0410 |
| GradCAM | 46.2% | 6.5% | 1.1% | -0.0073 | 0.0423 |
| Rollout | 39.8% | 5.4% | 2.2% | -0.0096 | 0.0416 |

## 4. Distribution of Sufficiency Scores

How often do the top-3 sentences alone reproduce the full prediction (|sufficiency| < 0.05)?

| Method | % |Suff| < 0.05 | % |Suff| < 0.10 | % |Suff| < 0.20 | Avg | Std |
|--------|----------------|----------------|----------------|-----|-----|
| Attn | 94.6% | 100.0% | 100.0% | -0.0105 | 0.0224 |
| G×I | 91.4% | 100.0% | 100.0% | -0.0023 | 0.0296 |
| IG | 87.1% | 100.0% | 100.0% | -0.0071 | 0.0309 |
| GradCAM | 86.0% | 98.9% | 100.0% | -0.0107 | 0.0338 |
| Rollout | 91.4% | 100.0% | 100.0% | -0.0058 | 0.0275 |

---

## 5. Faithfulness by Verdict Category

Do STRONG explanations score higher on faithfulness than MISLEADING ones?

| Method | Verdict | Avg Comp | Avg Suff | Avg FR | N |
|--------|---------|----------|----------|--------|---|
| Attn | STRONG | -0.0191 | +0.0031 | 0.0223 | 5 |
| Attn | ADEQUATE | -0.0073 | -0.0019 | 0.0304 | 22 |
| Attn | WEAK | -0.0082 | -0.0136 | 0.0310 | 13 |
| Attn | MISLEADING | -0.0039 | -0.0146 | 0.0305 | 53 |
| | | | | | |
| G×I | STRONG | -0.0229 | -0.0064 | 0.0230 | 7 |
| G×I | ADEQUATE | -0.0111 | -0.0050 | 0.0312 | 22 |
| G×I | WEAK | -0.0022 | -0.0009 | 0.0259 | 11 |
| G×I | MISLEADING | -0.0097 | -0.0010 | 0.0303 | 53 |
| | | | | | |
| IG | STRONG | -0.0128 | -0.0135 | 0.0128 | 5 |
| IG | ADEQUATE | -0.0055 | -0.0075 | 0.0282 | 22 |
| IG | WEAK | -0.0055 | -0.0148 | 0.0212 | 12 |
| IG | MISLEADING | -0.0087 | -0.0047 | 0.0339 | 54 |
| | | | | | |
| GradCAM | STRONG | -0.0143 | -0.0198 | 0.0144 | 6 |
| GradCAM | ADEQUATE | -0.0093 | +0.0025 | 0.0306 | 17 |
| GradCAM | WEAK | -0.0166 | -0.0139 | 0.0204 | 22 |
| GradCAM | MISLEADING | -0.0015 | -0.0128 | 0.0350 | 48 |
| | | | | | |
| Rollout | STRONG | -0.0173 | -0.0182 | 0.0204 | 6 |
| Rollout | ADEQUATE | -0.0198 | -0.0045 | 0.0356 | 20 |
| Rollout | WEAK | -0.0049 | -0.0070 | 0.0320 | 15 |
| Rollout | MISLEADING | -0.0061 | -0.0046 | 0.0289 | 52 |
| | | | | | |

---

## 6. Faithfulness When Model is Correct vs Wrong

| Method | Correct? | Avg Comp | Avg Suff | Avg FR | N |
|--------|----------|----------|----------|--------|---|
| Attn | Correct | -0.0077 | -0.0110 | 0.0321 | 48 |
| Attn | Wrong | -0.0044 | -0.0100 | 0.0280 | 45 |
| | | | | | |
| G×I | Correct | -0.0130 | -0.0009 | 0.0329 | 48 |
| G×I | Wrong | -0.0071 | -0.0038 | 0.0257 | 45 |
| | | | | | |
| IG | Correct | -0.0112 | -0.0047 | 0.0315 | 48 |
| IG | Wrong | -0.0041 | -0.0098 | 0.0280 | 45 |
| | | | | | |
| GradCAM | Correct | -0.0094 | -0.0185 | 0.0326 | 48 |
| GradCAM | Wrong | -0.0051 | -0.0024 | 0.0260 | 45 |
| | | | | | |
| Rollout | Correct | -0.0107 | -0.0092 | 0.0321 | 48 |
| Rollout | Wrong | -0.0083 | -0.0022 | 0.0284 | 45 |
| | | | | | |

---

## 7. Overall Method Ranking (composite score)

Composite = 0.4 × norm(Comprehensiveness) + 0.4 × norm(1/|Sufficiency|) + 0.2 × norm(Feature Removal)

| Rank | Method | Composite | Comp (norm) | Suff (norm) | FR (norm) |
|------|--------|-----------|-------------|-------------|-----------|
| 1 | **Attn** | 0.5615 | 1.0000 | 0.0208 | 0.7660 |
| 2 | **Rollout** | 0.4912 | 0.1445 | 0.5835 | 1.0000 |
| 3 | **IG** | 0.4857 | 0.5888 | 0.4252 | 0.4002 |
| 4 | **G×I** | 0.4000 | 0.0000 | 1.0000 | 0.0000 |
| 5 | **GradCAM** | 0.2826 | 0.7036 | 0.0000 | 0.0059 |