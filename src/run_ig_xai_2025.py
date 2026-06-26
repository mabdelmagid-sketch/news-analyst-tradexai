"""
Integrated Gradients XAI — 2025 Test Rows
==========================================
Replaces last-layer attention with Integrated Gradients (IG) on the CLS token.

IG measures which input tokens CAUSALLY pushed the model toward the
predicted class (BUY or DON'T BUY), rather than just where it looked.

Steps:
1. Load fine-tuned FinBERT
2. For each 2025 row, compute IG attributions w.r.t. predicted class logit
3. Map token attributions → sentence scores
4. Select top-3 sentences
5. Score alignment: do the IG-selected sentences match the prediction direction?
6. Compare with the old attention-based selections

Output:
  Reports/XAI_IG_2025_Results.csv
  Reports/XAI_IG_vs_Attention_2025.md
"""

import os, re, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import BertModel, BertTokenizerFast, logging as hf_logging

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

ROOT    = Path(__file__).parent
WEIGHTS = ROOT / "finetuned_sentiment_model.pth"
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IG_STEPS = 50   # interpolation steps for IG (50 is standard; more = more accurate, slower)

POSITIVE_KW = [
    "profit", "revenue", "growth", "earnings", "beat", "record", "raised",
    "guidance", "dividend", "upgrade", "buy", "overweight", "strong", "surge",
    "return", "equity", "expansion", "gain", "positive", "improvement",
    "increased", "higher", "outperform", "rally", "recovery", "robust",
]
NEGATIVE_KW = [
    "loss", "decline", "fall", "risk", "warning", "downgrade", "sell",
    "underperform", "pressure", "volatile", "volatility", "cut", "missed",
    "weak", "lower", "decrease", "concern", "default", "debt", "negative",
    "inflation", "uncertain", "drawdown", "underweight", "cautious", "drop",
    "dropped", "fell", "shrink", "plunge", "deteriorat",
]


# ── model ─────────────────────────────────────────────────────────────────────
class FineTunedSentimentModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(768, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 2),
        )

    def forward_from_embeds(self, inputs_embeds, attention_mask):
        """Forward pass starting from embeddings (needed for IG)."""
        out = self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )
        logits = self.classifier(out.last_hidden_state[:, 0, :])
        return logits

    def forward(self, input_ids, attention_mask):
        out = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True,
        )
        logits = self.classifier(out.last_hidden_state[:, 0, :])
        return logits, out.attentions


def load_model():
    print("Loading FinBERT + fine-tuned weights ...")
    tok   = BertTokenizerFast.from_pretrained("ProsusAI/finbert")
    base  = BertModel.from_pretrained("ProsusAI/finbert")
    model = FineTunedSentimentModel(base)
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    model.to(DEVICE).eval()
    # un-freeze base for gradient computation
    for p in model.base_model.parameters():
        p.requires_grad = True
    print(f"  OK (device={DEVICE})")
    return tok, model


# ── Integrated Gradients ──────────────────────────────────────────────────────
def integrated_gradients(model, input_ids, attention_mask, target_class, steps=IG_STEPS):
    """
    Compute IG attributions for each token w.r.t. target_class logit.

    Baseline: zero embedding vector (all zeros = no signal).
    Returns: np.array of shape [seq_len] — attribution score per token.
    """
    # get actual embeddings
    embed_layer = model.base_model.embeddings
    input_embeds = embed_layer(input_ids).detach()          # [1, seq, 768]
    baseline     = torch.zeros_like(input_embeds)           # zero baseline

    # interpolate from baseline to input
    alphas = torch.linspace(0, 1, steps, device=DEVICE)    # [steps]
    grad_sum = torch.zeros_like(input_embeds)               # [1, seq, 768]

    for alpha in alphas:
        interp = (baseline + alpha * (input_embeds - baseline)).requires_grad_(True)
        logits = model.forward_from_embeds(interp, attention_mask)
        score  = logits[0, target_class]                    # scalar
        score.backward()
        grad_sum += interp.grad.detach()

    # IG = (input - baseline) * avg_gradient
    avg_grads  = grad_sum / steps
    ig_embeds  = (input_embeds - baseline) * avg_grads      # [1, seq, 768]

    # collapse embedding dim → scalar per token (L2 norm is most stable)
    attributions = ig_embeds.squeeze(0).norm(dim=-1).cpu().numpy()  # [seq]
    return attributions


# ── helpers ───────────────────────────────────────────────────────────────────
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def score_sentences_with_ig(tok, ig_scores, attention_mask, text):
    """Map IG token attributions back to sentences."""
    enc      = tok(text, max_length=512, truncation=True,
                   padding="max_length", return_tensors="pt")
    tokens   = tok.convert_ids_to_tokens(enc["input_ids"][0])
    mask     = attention_mask.cpu().numpy()[0].astype(bool)
    ig_masked = ig_scores * mask

    # normalise to [0, 1]
    if ig_masked.max() > 0:
        ig_masked = ig_masked / ig_masked.max()

    sentences   = split_sentences(text)
    sent_scores = []
    for sent in sentences:
        sl    = sent.lower()
        score = sum(
            float(ig_masked[i])
            for i, t in enumerate(tokens)
            if t not in ("[CLS]", "[SEP]", "[PAD]")
            and t.replace("##", "").lower()
            and t.replace("##", "").lower() in sl
        )
        sent_scores.append(score)

    ranked = sorted(zip(sentences, sent_scores), key=lambda x: x[1], reverse=True)
    return ranked[:3], ranked[3:]


def keyword_alignment(sentence, prediction):
    """Returns (pos_count, neg_count, alignment 0-1)."""
    sl  = sentence.lower()
    pos = sum(1 for k in POSITIVE_KW if k in sl)
    neg = sum(1 for k in NEGATIVE_KW if k in sl)
    total = pos + neg
    if total == 0:
        return pos, neg, 0.5
    pos_ratio = pos / total
    score = pos_ratio if prediction == "BUY" else (1 - pos_ratio)
    return pos, neg, round(score, 4)


def verdict(top3, prediction):
    """
    STRONG   — avg alignment >= 0.70 and all 3 sentences have keywords
    ADEQUATE — avg alignment >= 0.55
    WEAK     — avg alignment >= 0.40 or missing keywords
    MISLEADING — avg alignment < 0.40
    """
    aligns    = [keyword_alignment(s, prediction)[2] for s, _ in top3]
    has_kw    = [keyword_alignment(s, prediction)[0] + keyword_alignment(s, prediction)[1] > 0
                 for s, _ in top3]
    avg_align = np.mean(aligns)
    coverage  = sum(has_kw) / max(len(has_kw), 1)

    if avg_align >= 0.70 and coverage >= 0.67:
        return "STRONG"
    elif avg_align >= 0.55:
        return "ADEQUATE"
    elif avg_align >= 0.40:
        return "WEAK"
    else:
        return "MISLEADING"


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    xai_df  = pd.read_csv(ROOT / "Reports" / "XAI_Full_TestSet_Evaluation.csv")
    text_df = pd.read_csv(ROOT / "Reports" / "Detailed_Test_Predictions.csv")
    # idx in xai_df = row index in text_df
    text_df = text_df.reset_index().rename(columns={"index": "idx"})
    df = xai_df.merge(text_df[["idx", "text"]], on="idx", how="left")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_2025 = df[df["date"].dt.year == 2025].copy().reset_index(drop=True)
    print(f"2025 rows: {len(df_2025)}")

    tok, model = load_model()

    records = []
    for i, row in df_2025.iterrows():
        if i % 10 == 0:
            print(f"  [{i+1}/{len(df_2025)}] {row.get('company','')}")

        text = str(row.get("text", "")).strip()
        # text column may not exist in XAI csv — reconstruct from sentences
        # fall back: join all 3 stored sentences as proxy text
        if not text or text == "nan":
            parts = [str(row.get(c, "")).strip() for c in ["sent1", "sent2", "sent3"]
                     if str(row.get(c, "")).strip()]
            text = " ".join(parts)
        if not text:
            continue

        enc = tok(text, max_length=512, truncation=True,
                  padding="max_length", return_tensors="pt")
        input_ids      = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)

        # --- forward for prediction ---
        with torch.no_grad():
            logits, attentions = model(input_ids, attention_mask)
        probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        label    = "BUY" if pred_idx == 1 else "DON'T BUY"
        conf     = float(probs[pred_idx])

        # --- IG attributions w.r.t. predicted class ---
        try:
            ig_scores = integrated_gradients(model, input_ids, attention_mask,
                                             target_class=pred_idx, steps=IG_STEPS)
        except Exception as e:
            print(f"    IG error row {i}: {e}")
            continue

        # --- sentence scoring with IG ---
        top3_ig, _ = score_sentences_with_ig(tok, ig_scores, attention_mask, text)

        # --- old attention top-3 (stored in CSV) ---
        old_sents = []
        for c in ["sent1", "sent2", "sent3"]:
            s = str(row.get(c, "")).strip()
            if s and s != "nan":
                old_sents.append(s)

        # --- verdicts ---
        new_verdict = verdict(top3_ig, label)
        old_verdict = verdict([(s, 0) for s in old_sents], label) if old_sents else "N/A"

        # --- keyword alignment scores ---
        ig_aligns  = [keyword_alignment(s, label)[2] for s, _ in top3_ig]
        old_aligns = [keyword_alignment(s, label)[2] for s in old_sents]

        records.append({
            "idx": int(row["idx"]),
            "date": str(row["date"])[:10],
            "company": row.get("company", ""),
            "true_label": row.get("true_label", ""),
            "prediction": label,
            "confidence": round(conf, 4),

            # IG results
            "ig_sent1": top3_ig[0][0] if len(top3_ig) > 0 else "",
            "ig_sent1_score": round(top3_ig[0][1], 4) if len(top3_ig) > 0 else 0,
            "ig_sent2": top3_ig[1][0] if len(top3_ig) > 1 else "",
            "ig_sent2_score": round(top3_ig[1][1], 4) if len(top3_ig) > 1 else 0,
            "ig_sent3": top3_ig[2][0] if len(top3_ig) > 2 else "",
            "ig_sent3_score": round(top3_ig[2][1], 4) if len(top3_ig) > 2 else 0,
            "ig_avg_alignment": round(np.mean(ig_aligns), 4) if ig_aligns else 0,
            "ig_verdict": new_verdict,

            # Old attention results (from stored CSV)
            "attn_sent1": old_sents[0] if len(old_sents) > 0 else "",
            "attn_sent2": old_sents[1] if len(old_sents) > 1 else "",
            "attn_sent3": old_sents[2] if len(old_sents) > 2 else "",
            "attn_avg_alignment": round(np.mean(old_aligns), 4) if old_aligns else 0,
            "attn_verdict": old_verdict,

            # Improvement
            "verdict_improved": (
                ["MISLEADING", "WEAK", "ADEQUATE", "STRONG"].index(new_verdict) >
                ["MISLEADING", "WEAK", "ADEQUATE", "STRONG"].index(old_verdict)
                if old_verdict != "N/A" else False
            ),
        })

    out_df = pd.DataFrame(records)
    out_path = ROOT / "Reports" / "XAI_IG_2025_Results.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(out_df)} rows -> {out_path}")

    # ── comparison summary ────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  XAI Method Comparison — 2025 Rows")
    print("=" * 64)

    ig_v   = out_df["ig_verdict"].value_counts()
    attn_v = out_df["attn_verdict"].value_counts()
    order  = ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]

    print(f"\n  {'Verdict':<12} {'Attention':>12} {'Integrated Grad':>16} {'Change':>8}")
    print("  " + "-" * 52)
    for v in order:
        a = attn_v.get(v, 0)
        b = ig_v.get(v, 0)
        diff = b - a
        sign = "+" if diff > 0 else ""
        print(f"  {v:<12} {a:>12}  {b:>14}  {sign+str(diff):>8}")

    print(f"\n  Avg alignment — Attention  : {out_df['attn_avg_alignment'].mean():.4f}")
    print(f"  Avg alignment — IG         : {out_df['ig_avg_alignment'].mean():.4f}")
    improved = out_df["verdict_improved"].sum()
    print(f"\n  Rows improved by IG        : {improved} / {len(out_df)}")

    # write markdown comparison report
    _write_comparison_md(out_df, ROOT / "Reports" / "XAI_IG_vs_Attention_2025.md")
    print(f"  Comparison report saved → Reports/XAI_IG_vs_Attention_2025.md")


def _write_comparison_md(df, path):
    order  = ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]
    ig_v   = df["ig_verdict"].value_counts()
    attn_v = df["attn_verdict"].value_counts()

    lines = [
        "# XAI Method Comparison: Integrated Gradients vs Attention — 2025",
        "",
        f"**Rows evaluated:** {len(df)}  ",
        f"**Model:** FinBERT fine-tuned (return-aware)  ",
        f"**Date:** 2026-05-08",
        "",
        "---",
        "",
        "## Verdict Distribution",
        "",
        "| Verdict | Attention | Integrated Gradients | Change |",
        "|---------|-----------|----------------------|--------|",
    ]
    for v in order:
        a = attn_v.get(v, 0)
        b = ig_v.get(v, 0)
        diff = b - a
        sign = "+" if diff > 0 else ""
        lines.append(f"| {v} | {a} ({a/len(df)*100:.1f}%) | {b} ({b/len(df)*100:.1f}%) | {sign}{diff} |")

    lines += [
        "",
        "## Alignment Score",
        "",
        f"| Method | Avg Alignment Score |",
        f"|--------|---------------------|",
        f"| Attention | {df['attn_avg_alignment'].mean():.4f} |",
        f"| Integrated Gradients | {df['ig_avg_alignment'].mean():.4f} |",
        "",
        "## Per-Row Comparison",
        "",
        "| idx | Date | Company | Signal | True | Attn Verdict | IG Verdict | Improved? |",
        "|-----|------|---------|--------|------|-------------|------------|-----------|",
    ]
    for _, r in df.iterrows():
        imp = "YES" if r["verdict_improved"] else "-"
        lines.append(
            f"| {r['idx']} | {r['date']} | {r['company']} | {r['prediction']} "
            f"| {r['true_label']} | {r['attn_verdict']} | {r['ig_verdict']} | {imp} |"
        )

    lines += [
        "",
        "## Top IG Sentence Examples",
        "",
        "### Best IG Explanations (STRONG)",
        "",
    ]
    strong_rows = df[df["ig_verdict"] == "STRONG"].head(5)
    for _, r in strong_rows.iterrows():
        lines += [
            f"**idx {r['idx']} — {r['company']} — {r['prediction']} (conf {r['confidence']:.1%})**",
            f"- {r['ig_sent1']}",
            f"- {r['ig_sent2']}",
            f"- {r['ig_sent3']}",
            "",
        ]

    lines += [
        "### Previously MISLEADING → Now STRONG/ADEQUATE via IG",
        "",
    ]
    improved = df[(df["attn_verdict"] == "MISLEADING") &
                  (df["ig_verdict"].isin(["STRONG", "ADEQUATE"]))]
    for _, r in improved.head(5).iterrows():
        lines += [
            f"**idx {r['idx']} — {r['company']} — {r['prediction']}**",
            f"- Attention selected: {r['attn_sent1'][:80]}...",
            f"- IG selected:        {r['ig_sent1'][:80]}...",
            "",
        ]

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
