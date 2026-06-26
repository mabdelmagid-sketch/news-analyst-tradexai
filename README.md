# News Analyst — TradeXAI

An end-to-end explainable AI pipeline that classifies Egyptian stock market (EGX) news articles into trading signals (BUY / DON'T BUY) and generates interpretable explanations for each decision.

Built as part of a Senior Thesis at the American University in Cairo (AUC).

---

## Pipeline Overview

```
News Article
     │
     ▼
┌─────────────────────┐
│  FinBERT Classifier  │  → BUY / DON'T BUY + confidence score
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   XAI Explainer     │  → Top 3 sentences driving the decision
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   Report Generator  │  → Plain-English analyst report
└─────────────────────┘
```

---

## Model

- **Base:** `ProsusAI/finbert` (12-layer BERT, frozen)
- **Classifier head:** `Dropout(0.3) → Linear(768→256) → ReLU → Dropout(0.2) → Linear(256→2)`
- **Training data:** ~681 EGX news articles labeled with next-day return outcomes
- **Dataset:** 31 Egyptian-listed companies

> Model weights (`finetuned_sentiment_model.pth`, 438MB) are not included in this repo due to file size. Download link available on request.

---

## XAI Methods Evaluated

| Method | Description |
|--------|-------------|
| Last-Layer Attention | CLS attention from final transformer layer (baseline) |
| All-Layers Attention | Average attention across all 12 layers |
| Gradient × Input | Element-wise gradient × token embedding |
| Integrated Gradients | 50-step path integral from zero baseline |
| GradCAM | Gradient w.r.t. last hidden layer activations |
| Attention Rollout | Attention propagated through all 12 layers |
| **DECA** | Contrastive gradient norm ratio with manifold weighting (novel) |

### DECA — Dual-Space Eigenpath Contrastive Attribution

For each token position *i*:

```
lambda_i  = ||grad log P(c*|x)_i||² / ||grad log P(c_bar|x)_i||²
deviation = ||x_i - mean(x)||
DECA_i    = max(lambda_i - 1, 0) * deviation_i
```

- `lambda_i > 1`: token gradient stronger for predicted class than contrastive class
- `lambda_i < 1`: token supports the alternative class (adversarial — zeroed)
- First application of contrastive gradient attribution to financial NLP

---

## Evaluation Metrics

- **Keyword Plausibility** — directional alignment of top sentences with financial keywords
- **Verdict Classification** — STRONG / ADEQUATE / WEAK / MISLEADING
- **Comprehensiveness** — confidence drop when top sentences are removed (higher = better)
- **Sufficiency** — confidence when only top sentences are used (lower = better)
- **AOPC** — Area Over Perturbation Curve (ERASER benchmark), deletion & insertion

---

## Key Results (93-row 2025 holdout)

| Method | % Misleading | Comprehensiveness |
|--------|-------------|-------------------|
| Attention | 54.8% | -0.0061 |
| Grad×Input | 57.0% | -0.0102 |
| Integ Grads | 57.0% | -0.0078 |
| GradCAM | 50.5% | -0.0073 |
| Rollout | 54.8% | -0.0096 |
| **DECA** | **51.6%** | **+0.0089** ✅ |

DECA is the only method with a positive comprehensiveness score, confirming its top sentences causally reflect model decisions.

---

## Project Structure

```
news-analyst-tradexai/
├── src/
│   ├── run_news_analyst_demo.py       # Full pipeline demo (FinBERT + XAI + RWKV report)
│   ├── run_news_analyst_t5.py         # Pipeline with T5 report generator
│   ├── run_deca_xai.py                # DECA XAI method + comparison runner
│   ├── run_xai_comparison_2025.py     # All 5 existing methods on 2025 holdout
│   ├── run_xai_full_testset.py        # Attention XAI on full 681-row test set
│   ├── run_xai_faithfulness.py        # Comprehensiveness & sufficiency evaluation
│   ├── run_xai_aopc.py                # AOPC deletion/insertion curves
│   ├── run_xai_full_investigation.py  # Extended per-sentence analysis
│   ├── run_xai_threshold.py           # Verdict threshold sensitivity
│   └── run_ig_xai_2025.py             # Standalone Integrated Gradients runner
├── reports/
│   ├── csv/                           # Evaluation results (CSVs)
│   ├── markdown/                      # Summary reports (Markdown)
│   └── visualizations/                # AOPC curves, comparison plots (PNG)
├── diagrams/
│   ├── News_Analyst_Module_Diagram.html   # Pipeline architecture diagram
│   └── News_Analyst_IO_Diagram.html       # Input/output flow diagram
├── sample_outputs/
│   ├── Sample_Analyst_Report.txt      # Example RWKV-generated report
│   └── Sample_Analyst_Report_T5.txt   # Example T5-generated report
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/mabdelmagid-sketch/news-analyst-tradexai.git
cd news-analyst-tradexai
pip install -r requirements.txt
```

Place `finetuned_sentiment_model.pth` in the root directory, then:

```bash
# Run the full pipeline on a sample article
python src/run_news_analyst_demo.py

# Run DECA XAI evaluation
python src/run_deca_xai.py

# Run all 6 XAI methods comparison
python src/run_xai_comparison_2025.py
```

---

## Stack

Python · PyTorch · HuggingFace Transformers · FinBERT · CUDA · Pandas · Matplotlib · Anthropic API

---

## Author

Mohamed Abdelmagid — AUC Senior Thesis, 2026
