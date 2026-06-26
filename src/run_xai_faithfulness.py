"""
XAI Faithfulness Evaluation
============================
Tests each XAI algorithm using three standard faithfulness metrics,
computed on the predicted-class probability (not just the label):

  1. Comprehensiveness  = P_full(c) - P_removed(c)
       Remove the top-3 selected sentences from the article.
       Higher = those sentences were genuinely important to the prediction.

  2. Sufficiency        = P_full(c) - P_only(c)
       Feed ONLY the top-3 selected sentences to the model.
       Lower (closer to 0) = the sentences alone reproduce the prediction.

  3. Feature Removal    = absolute drop in confidence after removing top-3
       |P_full(c) - P_removed(c)| — like comprehensiveness but unsigned,
       captures impact regardless of direction.

All three are computed per-row per-method using the fine-tuned FinBERT model.

Input:
  Reports/XAI_Full_Investigation.csv   (top-3 sentences per method per row)
  Reports/Detailed_Test_Predictions.csv (full article texts)

Output:
  Reports/XAI_Faithfulness.csv
  Reports/XAI_Faithfulness_Report.md
"""

import os, re, sys, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import BertModel, BertTokenizerFast, logging as hf_logging

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

ROOT    = Path(__file__).parent
WEIGHTS = ROOT / "finetuned_sentiment_model.pth"
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

METHODS = ["attention", "grad_input", "integ_grad", "gradcam", "rollout"]
SHORT   = {"attention":"Attn", "grad_input":"G×I", "integ_grad":"IG",
           "gradcam":"GradCAM", "rollout":"Rollout"}


# ── model ─────────────────────────────────────────────────────────────────────
class FineTunedSentimentModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(768, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 2),
        )

    def forward(self, input_ids, attention_mask):
        out = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_attentions=False, return_dict=True,
        )
        logits = self.classifier(out.last_hidden_state[:, 0, :])
        return logits


def load_model():
    print("Loading FinBERT + fine-tuned weights ...")
    tok   = BertTokenizerFast.from_pretrained("ProsusAI/finbert")
    base  = BertModel.from_pretrained("ProsusAI/finbert")
    model = FineTunedSentimentModel(base)
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    model.to(DEVICE).eval()
    print(f"  OK (device={DEVICE})")
    return tok, model


# ── inference helper ──────────────────────────────────────────────────────────
def get_prob(tok, model, text, predicted_class_idx):
    """Return P(predicted_class) for the given text. Returns 0.5 if text is empty."""
    text = text.strip()
    if not text:
        return 0.5
    enc = tok(text, max_length=512, truncation=True,
               padding="max_length", return_tensors="pt")
    ids   = enc["input_ids"].to(DEVICE)
    amask = enc["attention_mask"].to(DEVICE)
    with torch.no_grad():
        logits = model(ids, amask)
    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    return float(probs[predicted_class_idx])


def remove_sentences(full_text, sents):
    """Remove the given sentences from full_text (substring removal)."""
    text = full_text
    for s in sents:
        s = str(s).strip()
        if s and s in text:
            text = text.replace(s, " ")
    # collapse extra whitespace
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return text


def only_sentences(sents):
    """Concatenate only the selected sentences."""
    parts = [str(s).strip() for s in sents if str(s).strip() and str(s) != "nan"]
    return " ".join(parts)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    inv_path  = ROOT / "Reports" / "XAI_Full_Investigation.csv"
    text_path = ROOT / "Reports" / "Detailed_Test_Predictions.csv"
    out_csv   = ROOT / "Reports" / "XAI_Faithfulness.csv"
    out_md    = ROOT / "Reports" / "XAI_Faithfulness_Report.md"

    inv_df  = pd.read_csv(inv_path)
    text_df = pd.read_csv(text_path)

    # build idx -> full article text lookup
    # idx in XAI CSV = row position in text_df (0-based)
    text_col = "text" if "text" in text_df.columns else None
    if text_col is None:
        for c in ["article_text", "article", "content", "news_text", "body"]:
            if c in text_df.columns:
                text_col = c
                break
    if text_col is None:
        str_cols = text_df.select_dtypes(include="object").columns
        text_col = max(str_cols, key=lambda c: text_df[c].str.len().mean())
    print(f"Using text column: '{text_col}'")

    # idx is a row-position index into the full 681-row predictions CSV
    text_lookup = dict(zip(text_df.index, text_df[text_col]))

    tok, model = load_model()

    records = []
    n = len(inv_df)

    for i, row in inv_df.iterrows():
        idx        = row["idx"]
        full_text  = str(text_lookup.get(idx, ""))
        prediction = row["prediction"]          # "BUY" or "DON'T BUY"
        pred_idx   = 0 if prediction == "BUY" else 1   # class index

        # original full-text probability
        p_full = get_prob(tok, model, full_text, pred_idx)

        rec = {
            "idx":        idx,
            "date":       row["date"],
            "company":    row["company"],
            "prediction": prediction,
            "true_label": row["true_label"],
            "correct":    row["correct"],
            "confidence": row["confidence"],
            "p_full":     round(p_full, 4),
        }

        for m in METHODS:
            s1 = str(row.get(f"{m}_sent1", "")).strip()
            s2 = str(row.get(f"{m}_sent2", "")).strip()
            s3 = str(row.get(f"{m}_sent3", "")).strip()
            sents = [s for s in [s1, s2, s3] if s and s != "nan"]

            # --- Sufficiency: model sees ONLY top-3 sentences
            only_text   = only_sentences(sents)
            p_only      = get_prob(tok, model, only_text, pred_idx)

            # --- Comprehensiveness / Feature Removal: full text minus top-3
            removed_text = remove_sentences(full_text, sents)
            p_removed    = get_prob(tok, model, removed_text, pred_idx)

            comprehensiveness = round(p_full - p_removed, 4)   # higher = better
            sufficiency       = round(p_full - p_only,    4)   # lower = better
            feature_removal   = round(abs(p_full - p_removed), 4)

            rec[f"{m}_p_only"]           = round(p_only,    4)
            rec[f"{m}_p_removed"]        = round(p_removed, 4)
            rec[f"{m}_comprehensiveness"]= comprehensiveness
            rec[f"{m}_sufficiency"]      = sufficiency
            rec[f"{m}_feature_removal"]  = feature_removal

        records.append(rec)

        if (i + 1) % 10 == 1:
            pct = (i + 1) / n * 100
            print(f"  [{i+1}/{n}] {row['company']}  p_full={p_full:.3f}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(out_df)} rows -> {out_csv}")

    # ── report ────────────────────────────────────────────────────────────────
    lines = [
        "# XAI Faithfulness Evaluation — 2025 Test Rows",
        "",
        f"**Rows:** {len(out_df)}  |  **Model:** FinBERT fine-tuned  |  **Date:** 2026-05-08",
        "",
        "Metrics are computed on the **predicted-class probability** P(c).",
        "",
        "| Metric | Formula | Ideal |",
        "|--------|---------|-------|",
        "| Comprehensiveness | P_full(c) - P_removed(c) | **High** (removing top-3 hurts confidence) |",
        "| Sufficiency | P_full(c) - P_only(c) | **Low / near 0** (top-3 alone reproduce prediction) |",
        "| Feature Removal | |P_full(c) - P_removed(c)| | **High** (top-3 sentences had strong impact) |",
        "",
        "---",
        "",
        "## 1. Average Faithfulness Scores per Method",
        "",
        "| Method | Comprehensiveness | Sufficiency | Feature Removal | P_full avg | P_only avg | P_removed avg |",
        "|--------|-------------------|-------------|-----------------|------------|------------|---------------|",
    ]
    for m in METHODS:
        comp  = out_df[f"{m}_comprehensiveness"].mean()
        suff  = out_df[f"{m}_sufficiency"].mean()
        fr    = out_df[f"{m}_feature_removal"].mean()
        ponly = out_df[f"{m}_p_only"].mean()
        prem  = out_df[f"{m}_p_removed"].mean()
        pfull = out_df["p_full"].mean()
        lines.append(
            f"| {SHORT[m]} | {comp:+.4f} | {suff:+.4f} | {fr:.4f} | "
            f"{pfull:.4f} | {ponly:.4f} | {prem:.4f} |"
        )

    lines += [
        "",
        "> **Comprehensiveness > 0**: removing top-3 sentences lowers confidence in predicted class.",
        "> **Comprehensiveness < 0**: removing them actually *raises* confidence — the sentences were noise.",
        "> **Sufficiency near 0**: the top-3 sentences alone reproduce the same confidence as the full text.",
        "> **Sufficiency >> 0**: top-3 sentences alone are much less confident than the full article.",
        "",
        "---",
        "",
        "## 2. Ranking by Each Metric",
        "",
        "### Best Comprehensiveness (highest = most necessary features)",
        "",
    ]

    comp_rank = sorted(METHODS, key=lambda m: out_df[f"{m}_comprehensiveness"].mean(), reverse=True)
    for rank, m in enumerate(comp_rank, 1):
        v = out_df[f"{m}_comprehensiveness"].mean()
        lines.append(f"{rank}. **{SHORT[m]}** — {v:+.4f}")

    lines += ["", "### Best Sufficiency (closest to 0 = sentences alone reproduce prediction)", ""]
    suff_rank = sorted(METHODS, key=lambda m: abs(out_df[f"{m}_sufficiency"].mean()))
    for rank, m in enumerate(suff_rank, 1):
        v = out_df[f"{m}_sufficiency"].mean()
        lines.append(f"{rank}. **{SHORT[m]}** — {v:+.4f}")

    lines += ["", "### Best Feature Removal (highest = sentences had largest impact)", ""]
    fr_rank = sorted(METHODS, key=lambda m: out_df[f"{m}_feature_removal"].mean(), reverse=True)
    for rank, m in enumerate(fr_rank, 1):
        v = out_df[f"{m}_feature_removal"].mean()
        lines.append(f"{rank}. **{SHORT[m]}** — {v:.4f}")

    lines += [
        "",
        "---",
        "",
        "## 3. Distribution of Comprehensiveness Scores",
        "",
        "How often is comprehensiveness positive (features were necessary)?",
        "",
        "| Method | % Rows Comp > 0 | % Rows Comp > 0.05 | % Rows Comp > 0.10 | Avg | Std |",
        "|--------|----------------|--------------------|--------------------|-----|-----|",
    ]
    for m in METHODS:
        col = out_df[f"{m}_comprehensiveness"]
        p0    = (col > 0).mean() * 100
        p005  = (col > 0.05).mean() * 100
        p010  = (col > 0.10).mean() * 100
        avg   = col.mean()
        std   = col.std()
        lines.append(f"| {SHORT[m]} | {p0:.1f}% | {p005:.1f}% | {p010:.1f}% | {avg:+.4f} | {std:.4f} |")

    lines += [
        "",
        "## 4. Distribution of Sufficiency Scores",
        "",
        "How often do the top-3 sentences alone reproduce the full prediction (|sufficiency| < 0.05)?",
        "",
        "| Method | % |Suff| < 0.05 | % |Suff| < 0.10 | % |Suff| < 0.20 | Avg | Std |",
        "|--------|----------------|----------------|----------------|-----|-----|",
    ]
    for m in METHODS:
        col = out_df[f"{m}_sufficiency"].abs()
        p005 = (col < 0.05).mean() * 100
        p010 = (col < 0.10).mean() * 100
        p020 = (col < 0.20).mean() * 100
        avg  = out_df[f"{m}_sufficiency"].mean()
        std  = out_df[f"{m}_sufficiency"].std()
        lines.append(f"| {SHORT[m]} | {p005:.1f}% | {p010:.1f}% | {p020:.1f}% | {avg:+.4f} | {std:.4f} |")

    lines += [
        "",
        "---",
        "",
        "## 5. Faithfulness by Verdict Category",
        "",
        "Do STRONG explanations score higher on faithfulness than MISLEADING ones?",
        "",
        "| Method | Verdict | Avg Comp | Avg Suff | Avg FR | N |",
        "|--------|---------|----------|----------|--------|---|",
    ]
    # bring verdict columns into out_df
    verdict_cols = [f"{m}_verdict" for m in METHODS]
    faith_merged = out_df.merge(inv_df[["idx"] + verdict_cols], on="idx", how="left")

    for m in METHODS:
        for verdict in ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]:
            sub = faith_merged[faith_merged[f"{m}_verdict"] == verdict]
            if len(sub) == 0:
                continue
            comp = sub[f"{m}_comprehensiveness"].mean()
            suff = sub[f"{m}_sufficiency"].mean()
            fr   = sub[f"{m}_feature_removal"].mean()
            lines.append(f"| {SHORT[m]} | {verdict} | {comp:+.4f} | {suff:+.4f} | {fr:.4f} | {len(sub)} |")
        lines.append("| | | | | | |")

    lines += [
        "",
        "---",
        "",
        "## 6. Faithfulness When Model is Correct vs Wrong",
        "",
        "| Method | Correct? | Avg Comp | Avg Suff | Avg FR | N |",
        "|--------|----------|----------|----------|--------|---|",
    ]
    for m in METHODS:
        for corr_val, label in [(1, "Correct"), (0, "Wrong")]:
            sub = out_df[out_df["correct"] == corr_val]
            comp = sub[f"{m}_comprehensiveness"].mean()
            suff = sub[f"{m}_sufficiency"].mean()
            fr   = sub[f"{m}_feature_removal"].mean()
            lines.append(f"| {SHORT[m]} | {label} | {comp:+.4f} | {suff:+.4f} | {fr:.4f} | {len(sub)} |")
        lines.append("| | | | | | |")

    lines += [
        "",
        "---",
        "",
        "## 7. Overall Method Ranking (composite score)",
        "",
        "Composite = 0.4 × norm(Comprehensiveness) + 0.4 × norm(1/|Sufficiency|) + 0.2 × norm(Feature Removal)",
        "",
    ]
    # compute composite
    comp_avgs = {m: out_df[f"{m}_comprehensiveness"].mean() for m in METHODS}
    suff_avgs = {m: abs(out_df[f"{m}_sufficiency"].mean()) for m in METHODS}   # lower = better
    fr_avgs   = {m: out_df[f"{m}_feature_removal"].mean()  for m in METHODS}

    def norm01(d, higher_better=True):
        vals = list(d.values())
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {k: 0.5 for k in d}
        if higher_better:
            return {k: (v - mn) / (mx - mn) for k, v in d.items()}
        else:
            return {k: (mx - v) / (mx - mn) for k, v in d.items()}

    n_comp = norm01(comp_avgs, higher_better=True)
    n_suff = norm01(suff_avgs, higher_better=False)   # lower suff = better
    n_fr   = norm01(fr_avgs,   higher_better=True)

    composite = {m: 0.4*n_comp[m] + 0.4*n_suff[m] + 0.2*n_fr[m] for m in METHODS}
    ranked    = sorted(METHODS, key=lambda m: composite[m], reverse=True)

    lines += [
        "| Rank | Method | Composite | Comp (norm) | Suff (norm) | FR (norm) |",
        "|------|--------|-----------|-------------|-------------|-----------|",
    ]
    for rank, m in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | **{SHORT[m]}** | {composite[m]:.4f} | "
            f"{n_comp[m]:.4f} | {n_suff[m]:.4f} | {n_fr[m]:.4f} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved -> {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
