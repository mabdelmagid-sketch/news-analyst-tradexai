# XAI AOPC Evaluation — Area Over the Perturbation Curve

**Rows:** 93  |  **Max rank tested:** 5

Based on the ERASER benchmark (DeYoung et al., ACL 2020).

| Metric | Formula | Ideal |
|--------|---------|-------|
| AOPC Deletion | avg(P_full - P_removed_k) for k=1..5 | **High** (sentences were necessary) |
| AOPC Insertion | avg(|P_full - P_only_k|) for k=1..5 | **Low** (sentences alone sufficient) |

---

## 1. AOPC Summary — All Methods

| Method | AOPC Deletion | AOPC Insertion | Rank (Deletion) | Rank (Insertion) |
|--------|:-------------:|:--------------:|:---------------:|:----------------:|
| Attn | +0.0840 | 0.0880 | #1 | #3 |
| G×I | +0.0829 | 0.0882 | #4 | #4 |
| IG | +0.0831 | 0.0895 | #3 | #5 |
| GradCAM | +0.0840 | 0.0871 | #2 | #1 |
| Rollout | +0.0808 | 0.0877 | #5 | #2 |

---

## 2. Deletion Curve — Average P_full - P_removed at Each Rank

How much confidence drops as we remove top-1, top-2, ... top-5 sentences.
Steeper drop = sentences more necessary.

| Method | k=1 | k=2 | k=3 | k=4 | k=5 | AOPC |
|--------|-----|-----|-----|-----|-----|------|
| Attn | +0.0893 | +0.0874 | +0.0869 | +0.0832 | +0.0734 | +0.0840 |
| G×I | +0.0900 | +0.0900 | +0.0857 | +0.0755 | +0.0732 | +0.0829 |
| IG | +0.0900 | +0.0878 | +0.0852 | +0.0781 | +0.0741 | +0.0831 |
| GradCAM | +0.0915 | +0.0870 | +0.0857 | +0.0818 | +0.0739 | +0.0840 |
| Rollout | +0.0900 | +0.0843 | +0.0834 | +0.0762 | +0.0699 | +0.0808 |

## 3. Insertion Curve — Average |P_full - P_only| at Each Rank

How much confidence gap closes as we add top-1, top-2, ... top-5 sentences.
Faster closing = sentences more sufficient.

| Method | k=1 | k=2 | k=3 | k=4 | k=5 | AOPC |
|--------|-----|-----|-----|-----|-----|------|
| Attn | 0.0932 | 0.0900 | 0.0836 | 0.0867 | 0.0866 | 0.0880 |
| G×I | 0.0867 | 0.0896 | 0.0870 | 0.0893 | 0.0884 | 0.0882 |
| IG | 0.0891 | 0.0896 | 0.0890 | 0.0895 | 0.0903 | 0.0895 |
| GradCAM | 0.0829 | 0.0873 | 0.0875 | 0.0890 | 0.0886 | 0.0871 |
| Rollout | 0.0831 | 0.0882 | 0.0893 | 0.0882 | 0.0895 | 0.0877 |

---

## 4. AOPC by Model Correctness

| Method | AOPC Del (Correct) | AOPC Del (Wrong) | AOPC Ins (Correct) | AOPC Ins (Wrong) |
|--------|-------------------|-----------------|-------------------|-----------------|
| Attn | +0.0828 | +0.0854 | 0.0869 | 0.0891 |
| G×I | +0.0792 | +0.0868 | 0.0890 | 0.0873 |
| IG | +0.0799 | +0.0864 | 0.0893 | 0.0897 |
| GradCAM | +0.0837 | +0.0843 | 0.0830 | 0.0915 |
| Rollout | +0.0775 | +0.0842 | 0.0864 | 0.0890 |

---

## 5. Final Ranking

Composite = 0.5 × norm(AOPC_del) + 0.5 × norm(1/AOPC_ins)

| Rank | Method | AOPC Del | AOPC Ins | Composite |
|------|--------|----------|----------|-----------|
| 1 | **GradCAM** | +0.0840 | 0.0871 | 0.9927 |
| 2 | **Attn** | +0.0840 | 0.0880 | 0.8100 |
| 3 | **G×I** | +0.0829 | 0.0882 | 0.5960 |
| 4 | **Rollout** | +0.0808 | 0.0877 | 0.3747 |
| 5 | **IG** | +0.0831 | 0.0895 | 0.3517 |