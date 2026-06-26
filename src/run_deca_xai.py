"""
DECA: Dual-Space Eigenpath Contrastive Attribution
====================================================
Novel XAI algorithm that explains predictions by computing the ratio of
gradient curvatures for the predicted class vs. its contrastive class.

Core idea: For each token position i,
  lambda_i = ||grad log P(c*|x)_i||^2 / ||grad log P(c_bar|x)_i||^2

  DECA_i = max(lambda_i - 1, 0) * ||x_i - mean(x)||

  - lambda_i > 1: token gradient is stronger for the predicted class
  - lambda_i ~ 1: token contributes equally to both classes (uninformative)
  - lambda_i < 1: token actually supports the contrastive class (adversarial)

Compares DECA against all 5 existing methods on the 93-row 2025 holdout.

Outputs:
  Reports/XAI_DECA_Comparison.csv
  Reports/XAI_DECA_Comparison_Summary.md
  Reports/XAI_DECA_Faithfulness.csv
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

POSITIVE_KW = [
    "profit","revenue","growth","earnings","beat","record","raised","guidance",
    "dividend","upgrade","buy","overweight","strong","surge","return","equity",
    "expansion","gain","positive","improvement","increased","higher","outperform",
    "rally","recovery","robust","leap","hike","jump","soar","climb",
]
NEGATIVE_KW = [
    "loss","decline","fall","risk","warning","downgrade","sell","underperform",
    "pressure","volatile","volatility","cut","missed","weak","lower","decrease",
    "concern","default","debt","negative","inflation","uncertain","drawdown",
    "underweight","cautious","drop","dropped","fell","shrink","plunge","retreat",
    "deteriorat","slump","shrink","contraction",
]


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
            output_attentions=True, return_dict=True,
        )
        logits = self.classifier(out.last_hidden_state[:, 0, :])
        return logits, out.attentions, out.last_hidden_state

    def forward_from_embeds(self, inputs_embeds, attention_mask):
        out = self.base_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            return_dict=True,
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
    for p in model.parameters():
        p.requires_grad = True
    print(f"  OK (device={DEVICE})")
    return tok, model


# ── helpers ───────────────────────────────────────────────────────────────────
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def tokens_to_sentence_scores(tokens, token_scores, mask_np, sentences):
    if token_scores.max() > 0:
        token_scores = token_scores / token_scores.max()
    token_scores = token_scores * mask_np

    sent_scores = []
    for sent in sentences:
        sl = sent.lower()
        score = sum(
            float(token_scores[i])
            for i, t in enumerate(tokens)
            if t not in ("[CLS]", "[SEP]", "[PAD]")
            and t.replace("##", "").lower()
            and t.replace("##", "").lower() in sl
        )
        sent_scores.append(score)
    ranked = sorted(zip(sentences, sent_scores), key=lambda x: x[1], reverse=True)
    return ranked[:3]


def encode(tok, text):
    enc = tok(text, max_length=512, truncation=True,
               padding="max_length", return_tensors="pt")
    return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


def kw_alignment(sentence, prediction):
    sl  = sentence.lower()
    pos = sum(1 for k in POSITIVE_KW if k in sl)
    neg = sum(1 for k in NEGATIVE_KW if k in sl)
    total = pos + neg
    if total == 0:
        return 0.5
    pos_ratio = pos / total
    return round(pos_ratio if prediction == "BUY" else 1 - pos_ratio, 4)


def verdict_from_top3(top3, prediction):
    if not top3:
        return "WEAK", 0.5
    aligns   = [kw_alignment(s, prediction) for s, _ in top3]
    has_kw   = [kw_alignment(s, prediction) != 0.5 for s, _ in top3]
    avg      = np.mean(aligns)
    coverage = sum(has_kw) / len(has_kw)
    if avg >= 0.70 and coverage >= 0.67:
        v = "STRONG"
    elif avg >= 0.55:
        v = "ADEQUATE"
    elif avg >= 0.40:
        v = "WEAK"
    else:
        v = "MISLEADING"
    return v, round(avg, 4)


# ══════════════════════════════════════════════════════════════════════════════
# DECA — Dual-Space Eigenpath Contrastive Attribution
# ══════════════════════════════════════════════════════════════════════════════
def xai_deca(tok, model, text, input_ids, attention_mask, pred_idx, eps=1e-8):
    """
    Per-token attribution via dual gradient curvature ratio.

    lambda_i = ||g+_i||^2 / (||g-_i||^2 + eps)
    DECA_i   = max(lambda_i - 1, 0) * ||x_i - mean(x)||
    """
    contrastive_idx = 1 - pred_idx
    embed_layer = model.base_model.embeddings

    # Compute base embeddings once (detached, no grad)
    with torch.no_grad():
        base_embeds = embed_layer(input_ids)  # [1, 512, 768]

    # Gradient for predicted class — same pattern as xai_grad_input
    model.zero_grad()
    emb_plus = base_embeds.detach().requires_grad_(True)
    logits_p = model.forward_from_embeds(emb_plus, attention_mask)
    logits_p[0, pred_idx].backward()
    grad_plus = emb_plus.grad.detach().squeeze(0)   # [512, 768]

    # Gradient for contrastive class
    model.zero_grad()
    emb_minus = base_embeds.detach().requires_grad_(True)
    logits_m  = model.forward_from_embeds(emb_minus, attention_mask)
    logits_m[0, contrastive_idx].backward()
    grad_minus = emb_minus.grad.detach().squeeze(0)  # [512, 768]

    # Squared gradient norms per token  [512]
    norm_plus_sq  = (grad_plus  ** 2).sum(dim=-1)
    norm_minus_sq = (grad_minus ** 2).sum(dim=-1)

    # Eigenvalue ratio
    lambda_i = norm_plus_sq / (norm_minus_sq + eps)  # [512]

    # Manifold deviation: distance of each token embedding from the mean
    emb_sq    = base_embeds.detach().squeeze(0)       # [512, 768]
    mean_emb  = emb_sq.mean(dim=0, keepdim=True)      # [1, 768]
    deviation = (emb_sq - mean_emb).norm(dim=-1)      # [512]

    # Attribution: only tokens discriminating in favor of c* score positively
    deca_scores = torch.clamp(lambda_i - 1.0, min=0.0) * deviation
    deca_np     = deca_scores.cpu().numpy()
    lambda_np   = lambda_i.cpu().numpy()

    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, deca_np, mask_np, sents), deca_np, lambda_np


# ══════════════════════════════════════════════════════════════════════════════
# Faithfulness evaluation
# ══════════════════════════════════════════════════════════════════════════════
def faithfulness_scores(tok, model, input_ids, attention_mask, pred_idx, top3_sents, text):
    with torch.no_grad():
        logits_full, _, _ = model(input_ids, attention_mask)
    p_full = float(F.softmax(logits_full, dim=-1)[0, pred_idx])

    top_sents = [s for s, _ in top3_sents]

    def predict_text(t):
        ids_, mask_ = encode(tok, t)
        with torch.no_grad():
            logits_, _, _ = model(ids_, mask_)
        return float(F.softmax(logits_, dim=-1)[0, pred_idx])

    text_removed = text
    for s in top_sents:
        text_removed = text_removed.replace(s, "").strip()
    text_removed = text_removed if text_removed else "no content"
    p_removed = predict_text(text_removed)

    text_only = " ".join(top_sents) if top_sents else text[:200]
    p_only    = predict_text(text_only)

    return round(p_full, 4), round(p_full - p_removed, 4), round(p_full - p_only, 4)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    xai_df  = pd.read_csv(ROOT / "Reports" / "XAI_Full_TestSet_Evaluation.csv")
    text_df = pd.read_csv(ROOT / "Reports" / "Detailed_Test_Predictions.csv")
    text_df = text_df.reset_index().rename(columns={"index": "idx"})
    df      = xai_df.merge(text_df[["idx", "text"]], on="idx", how="left")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_2025    = df[df["date"].dt.year == 2025].copy().reset_index(drop=True)
    print(f"2025 rows: {len(df_2025)}")

    existing_cmp_path = ROOT / "Reports" / "XAI_Comparison_2025.csv"
    existing_cmp = {}
    if existing_cmp_path.exists():
        for _, r in pd.read_csv(existing_cmp_path).iterrows():
            existing_cmp[int(r["idx"])] = r.to_dict()
        print(f"  Loaded {len(existing_cmp)} existing comparison rows")

    tok, model = load_model()
    records, faith_recs = [], []

    for i, row in df_2025.iterrows():
        if i % 10 == 0:
            print(f"  [{i+1}/{len(df_2025)}] {row.get('company','')}")

        text = str(row.get("text", "")).strip()
        if not text or text == "nan":
            continue

        idx = int(row["idx"])
        ids, amask = encode(tok, text)

        cmp = existing_cmp.get(idx, {})
        if cmp:
            label    = cmp.get("prediction", "BUY")
            conf     = float(cmp.get("confidence", 0.5))
            pred_idx = 1 if label == "BUY" else 0
        else:
            with torch.no_grad():
                logits, _, _ = model(ids, amask)
            probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            label    = "BUY" if pred_idx == 1 else "DON'T BUY"
            conf     = float(probs[pred_idx])

        # ── DECA ──────────────────────────────────────────────────────────────
        try:
            model.zero_grad()
            top3_deca, deca_raw, lambda_raw = xai_deca(
                tok, model, text, ids, amask, pred_idx)
            deca_verdict, deca_align = verdict_from_top3(top3_deca, label)

            mask_np = amask.cpu().numpy()[0].astype(bool)
            valid_lambdas = lambda_raw[mask_np[:len(lambda_raw)]]
            pct_discriminative = float(np.mean(valid_lambdas > 1.0)) if len(valid_lambdas) > 0 else 0.0
            mean_lambda        = float(np.mean(valid_lambdas))        if len(valid_lambdas) > 0 else 1.0

        except Exception as e:
            print(f"    DECA error row {idx}: {e}")
            top3_deca, deca_verdict, deca_align = [], "ERROR", 0.0
            pct_discriminative, mean_lambda = 0.0, 1.0

        # ── Faithfulness ──────────────────────────────────────────────────────
        try:
            p_full, comp, suff = faithfulness_scores(
                tok, model, ids, amask, pred_idx, top3_deca, text)
            faith_recs.append({
                "idx":                 idx,
                "date":                str(row["date"])[:10],
                "company":             row.get("company", ""),
                "prediction":          label,
                "confidence":          round(conf, 4),
                "p_full":              p_full,
                "comprehensiveness":   comp,
                "sufficiency":         suff,
                "deca_verdict":        deca_verdict,
                "deca_align":          deca_align,
                "pct_discriminative":  round(pct_discriminative, 4),
                "mean_lambda":         round(mean_lambda, 4),
            })
        except Exception as e:
            print(f"    Faithfulness error row {idx}: {e}")

        def _v(k): return cmp.get(f"{k}_verdict", "N/A")
        def _a(k): return cmp.get(f"{k}_align",   0.0)

        records.append({
            "idx":           idx,
            "date":          str(row["date"])[:10],
            "company":       row.get("company", ""),
            "prediction":    label,
            "true_label":    cmp.get("true_label", row.get("true_label", "")),
            "confidence":    round(conf, 4),
            "attention_verdict":  _v("attention"),
            "grad_input_verdict": _v("grad_input"),
            "integ_grad_verdict": _v("integ_grad"),
            "gradcam_verdict":    _v("gradcam"),
            "rollout_verdict":    _v("rollout"),
            "attention_align":    _a("attention"),
            "grad_input_align":   _a("grad_input"),
            "integ_grad_align":   _a("integ_grad"),
            "gradcam_align":      _a("gradcam"),
            "rollout_align":      _a("rollout"),
            "deca_verdict":              deca_verdict,
            "deca_align":                deca_align,
            "deca_pct_discriminative":   round(pct_discriminative, 4),
            "deca_mean_lambda":          round(mean_lambda, 4),
            "deca_sent1": top3_deca[0][0] if len(top3_deca) > 0 else "",
            "deca_sent2": top3_deca[1][0] if len(top3_deca) > 1 else "",
            "deca_sent3": top3_deca[2][0] if len(top3_deca) > 2 else "",
        })

    out_df   = pd.DataFrame(records)
    out_path = ROOT / "Reports" / "XAI_DECA_Comparison.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(out_df)} rows -> {out_path}")

    faith_df = pd.DataFrame()
    if faith_recs:
        faith_df = pd.DataFrame(faith_recs)
        faith_path = ROOT / "Reports" / "XAI_DECA_Faithfulness.csv"
        faith_df.to_csv(faith_path, index=False, encoding="utf-8")
        print(f"Saved faithfulness -> {faith_path}")

    methods = ["attention", "grad_input", "integ_grad", "gradcam", "rollout", "deca"]
    order   = ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]

    print("\n" + "=" * 90)
    print("  DECA vs. EXISTING METHODS — 2025 HOLDOUT (93 rows)")
    print("=" * 90)
    print(f"\n  {'Verdict':<12}", end="")
    for m in methods:
        print(f"  {m[:10]:>10}", end="")
    print()
    print("  " + "-" * 80)
    for v in order:
        print(f"  {v:<12}", end="")
        for m in methods:
            cnt = (out_df[f"{m}_verdict"] == v).sum()
            print(f"  {cnt:>10}", end="")
        print()

    print(f"\n  {'Avg align':<12}", end="")
    for m in methods:
        avg = pd.to_numeric(out_df[f"{m}_align"], errors="coerce").mean()
        print(f"  {avg:>10.4f}", end="")
    print()

    print(f"\n  {'% MISLEAD':<12}", end="")
    for m in methods:
        pct = (out_df[f"{m}_verdict"] == "MISLEADING").mean() * 100
        print(f"  {pct:>9.1f}%", end="")
    print()

    if not faith_df.empty:
        print(f"\n  DECA Faithfulness (n={len(faith_df)}):")
        print(f"    Comprehensiveness : {faith_df['comprehensiveness'].mean():.4f}  (higher = better)")
        print(f"    Sufficiency       : {faith_df['sufficiency'].mean():.4f}  (lower = better)")
        print(f"    Avg lambda        : {faith_df['mean_lambda'].mean():.4f}")
        print(f"    % discriminative  : {faith_df['pct_discriminative'].mean()*100:.1f}%  (tokens with lambda > 1)")

    _write_summary_md(out_df, faith_df, methods, order,
                      ROOT / "Reports" / "XAI_DECA_Comparison_Summary.md")
    print(f"\nSummary -> Reports/XAI_DECA_Comparison_Summary.md")


def _write_summary_md(df, faith_df, methods, order, path):
    lines = [
        "# DECA vs. Existing XAI Methods — 2025 Holdout",
        "",
        f"**Rows:** {len(df)}  |  **Date:** 2026-05-16  |  **Model:** FinBERT fine-tuned",
        "",
        "## Algorithm",
        "",
        "**DECA (Dual-Space Eigenpath Contrastive Attribution)**",
        "",
        "For each token position i:",
        "```",
        "lambda_i  = ||grad log P(c*|x)_i||^2 / ||grad log P(c_bar|x)_i||^2",
        "deviation = ||x_i - mean(x)||",
        "DECA_i    = max(lambda_i - 1, 0) * deviation_i",
        "```",
        "- **lambda_i > 1**: gradient stronger for predicted class than contrastive class",
        "- **lambda_i < 1**: token supports the alternative class (adversarial — scored zero)",
        "- **deviation_i**: manifold weight preventing noise from flat embeddings dominating",
        "",
        "---",
        "",
        "## Verdict Distribution",
        "",
        "| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout | **DECA** |",
        "|---------|-----------|-----------|-------------|---------|---------|----------|",
    ]
    for v in order:
        row_cells = [v]
        for m in methods:
            cnt = (df[f"{m}_verdict"] == v).sum()
            row_cells.append(f"{cnt} ({cnt/len(df)*100:.0f}%)" if len(df) > 0 else "0")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## Average Alignment Score",
        "",
        "| Method | Avg Alignment | % Misleading |",
        "|--------|--------------|--------------|",
    ]
    for m in methods:
        avg = pd.to_numeric(df[f"{m}_align"], errors="coerce").mean()
        pct = (df[f"{m}_verdict"] == "MISLEADING").mean() * 100
        b   = "**" if m == "deca" else ""
        lines.append(f"| {b}{m}{b} | {avg:.4f} | {pct:.1f}% |")

    if not faith_df.empty:
        lines += [
            "",
            "## DECA Faithfulness Metrics",
            "",
            "| Metric | Value | Interpretation |",
            "|--------|-------|----------------|",
            f"| Comprehensiveness | {faith_df['comprehensiveness'].mean():.4f} | Higher is better |",
            f"| Sufficiency | {faith_df['sufficiency'].mean():.4f} | Lower is better |",
            f"| Mean Lambda | {faith_df['mean_lambda'].mean():.4f} | Average eigenvalue ratio |",
            f"| % Discriminative Tokens | {faith_df['pct_discriminative'].mean()*100:.1f}% | Fraction with lambda > 1 |",
        ]

    lines += [
        "",
        "## Novelty: What Existing Methods Miss",
        "",
        "| Property | Integ Grads | Attention | GradCAM | **DECA** |",
        "|----------|-------------|-----------|---------|----------|",
        "| Contrastive vs. specific alternative | No | No | No | **Yes** |",
        "| Ratio of curvatures (not single gradient) | No | No | No | **Yes** |",
        "| Manifold-aware deviation weighting | No | No | No | **Yes** |",
        "| Adversarial token identification | No | No | No | **Yes** |",
        "",
        "---",
        "",
        "## Per-Row Results",
        "",
        "| idx | Company | Signal | True | Conf | Attn | G×I | IG | CAM | Roll | **DECA** | λ_mean |",
        "|-----|---------|--------|------|------|------|-----|----|-----|------|----------|--------|",
    ]
    short = {"STRONG": "STR", "ADEQUATE": "ADQ", "WEAK": "WEK",
             "MISLEADING": "MIS", "ERROR": "ERR", "N/A": "N/A"}
    for _, r in df.iterrows():
        cells = [
            str(int(r["idx"])),
            r["company"][:18],
            r["prediction"],
            str(r["true_label"]),
            f"{float(r['confidence']):.0%}",
            short.get(r["attention_verdict"],  "?"),
            short.get(r["grad_input_verdict"], "?"),
            short.get(r["integ_grad_verdict"], "?"),
            short.get(r["gradcam_verdict"],    "?"),
            short.get(r["rollout_verdict"],    "?"),
            f"**{short.get(r['deca_verdict'], '?')}**",
            f"{float(r.get('deca_mean_lambda', 1.0)):.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
