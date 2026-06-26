"""
XAI Algorithm Comparison — 2025 Test Rows
==========================================
Runs 5 XAI methods on the 93 2025 rows and compares sentence selection quality:

  1. Attention       — last-layer CLS attention row (baseline)
  2. Gradient x Input— gradient of logit * input embedding (fast, token-level)
  3. Integrated Grads— interpolation from zero baseline to input (causal)
  4. GradCAM         — gradient of logit w.r.t. last hidden layer activations
  5. Attention Rollout— attention propagated through all 12 layers (global view)

Output:
  Reports/XAI_Comparison_2025.csv
  Reports/XAI_Comparison_2025_Summary.md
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
    """Map per-token scores to sentences via substring matching."""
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


# ══════════════════════════════════════════════════════════════════════════════
# XAI METHOD 1 — Attention (last-layer CLS row)
# ══════════════════════════════════════════════════════════════════════════════
def xai_attention(tok, model, text, input_ids, attention_mask):
    with torch.no_grad():
        _, attentions, _ = model(input_ids, attention_mask)
    last = attentions[-1].squeeze(0).mean(dim=0)
    cls_row = last[0].cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, cls_row, mask_np, sents)


# ══════════════════════════════════════════════════════════════════════════════
# XAI METHOD 2 — Gradient × Input
# ══════════════════════════════════════════════════════════════════════════════
def xai_grad_input(tok, model, text, input_ids, attention_mask, target_class):
    embed_layer  = model.base_model.embeddings
    input_embeds = embed_layer(input_ids).detach().requires_grad_(True)
    logits       = model.forward_from_embeds(input_embeds, attention_mask)
    logits[0, target_class].backward()

    # gradient * input, L2 norm per token
    gi_scores = (input_embeds.grad * input_embeds).detach()
    gi_scores = gi_scores.squeeze(0).norm(dim=-1).cpu().numpy()

    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, gi_scores, mask_np, sents)


# ══════════════════════════════════════════════════════════════════════════════
# XAI METHOD 3 — Integrated Gradients (50 steps)
# ══════════════════════════════════════════════════════════════════════════════
def xai_integrated_gradients(tok, model, text, input_ids, attention_mask,
                              target_class, steps=50):
    embed_layer  = model.base_model.embeddings
    input_embeds = embed_layer(input_ids).detach()
    baseline     = torch.zeros_like(input_embeds)
    grad_sum     = torch.zeros_like(input_embeds)

    for alpha in torch.linspace(0, 1, steps, device=DEVICE):
        interp = (baseline + alpha * (input_embeds - baseline)).requires_grad_(True)
        logits = model.forward_from_embeds(interp, attention_mask)
        logits[0, target_class].backward()
        grad_sum += interp.grad.detach()

    ig = ((input_embeds - baseline) * (grad_sum / steps)).squeeze(0)
    ig_scores = ig.norm(dim=-1).cpu().numpy()

    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, ig_scores, mask_np, sents)


# ══════════════════════════════════════════════════════════════════════════════
# XAI METHOD 4 — GradCAM (gradient w.r.t. last hidden layer)
# ══════════════════════════════════════════════════════════════════════════════
def xai_gradcam(tok, model, text, input_ids, attention_mask, target_class):
    # hook to capture last hidden state
    hidden_states = {}
    def hook_fn(module, inp, out):
        hidden_states["last"] = out[0]   # [1, seq, 768]

    handle = model.base_model.encoder.layer[-1].register_forward_hook(hook_fn)
    logits, _, _ = model(input_ids, attention_mask)
    handle.remove()

    h = hidden_states["last"]            # [1, seq, 768]
    logits[0, target_class].backward()

    # gradient of logit w.r.t. each position's hidden vector
    grads   = h.grad                     # [1, seq, 768]
    weights = grads.mean(dim=-1)         # [1, seq] — avg gradient per position

    cam = (weights * h.norm(dim=-1)).squeeze(0).detach().cpu().numpy()
    cam = np.maximum(cam, 0)             # ReLU — only positive contributions

    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, cam, mask_np, sents)


# ══════════════════════════════════════════════════════════════════════════════
# XAI METHOD 5 — Attention Rollout (propagate attention through all layers)
# ══════════════════════════════════════════════════════════════════════════════
def xai_rollout(tok, model, text, input_ids, attention_mask):
    with torch.no_grad():
        _, attentions, _ = model(input_ids, attention_mask)

    seq_len = input_ids.shape[1]
    rollout = torch.eye(seq_len, device=DEVICE)

    for layer_attn in attentions:
        # layer_attn: [1, 12, seq, seq]
        avg = layer_attn.squeeze(0).mean(dim=0)   # [seq, seq]
        # add residual (identity) and renormalize rows
        aug = avg + torch.eye(seq_len, device=DEVICE)
        aug = aug / aug.sum(dim=-1, keepdim=True)
        rollout = aug @ rollout

    cls_row = rollout[0].cpu().numpy()   # CLS row after propagation

    tokens  = tok.convert_ids_to_tokens(input_ids[0])
    mask_np = attention_mask.cpu().numpy()[0].astype(bool)
    sents   = split_sentences(text)
    return tokens_to_sentence_scores(tokens, cls_row, mask_np, sents)


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation helpers
# ══════════════════════════════════════════════════════════════════════════════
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


VERDICT_RANK = {"MISLEADING": 0, "WEAK": 1, "ADEQUATE": 2, "STRONG": 3}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    xai_df  = pd.read_csv(ROOT / "Reports" / "XAI_Full_TestSet_Evaluation.csv")
    text_df = pd.read_csv(ROOT / "Reports" / "Detailed_Test_Predictions.csv")
    text_df = text_df.reset_index().rename(columns={"index": "idx"})
    df      = xai_df.merge(text_df[["idx", "text"]], on="idx", how="left")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_2025 = df[df["date"].dt.year == 2025].copy().reset_index(drop=True)
    print(f"2025 rows: {len(df_2025)}")

    # Load existing results for Attention and IG (already computed)
    ig_done = pd.read_csv(ROOT / "Reports" / "XAI_IG_2025_Results.csv")
    existing = {
        int(r["idx"]): {
            "attention":  (r["attn_verdict"],  r["attn_avg_alignment"]),
            "integ_grad": (r["ig_verdict"],     r["ig_avg_alignment"]),
            "prediction": r["prediction"],
            "confidence": r["confidence"],
            "true_label": r["true_label"],
        }
        for _, r in ig_done.iterrows()
    }
    print(f"  Loaded {len(existing)} existing Attention + IG results")

    tok, model = load_model()
    records = []

    for i, row in df_2025.iterrows():
        if i % 10 == 0:
            print(f"  [{i+1}/{len(df_2025)}] {row.get('company','')}")

        text = str(row.get("text", "")).strip()
        if not text or text == "nan":
            continue

        ids, amask = encode(tok, text)

        # use cached prediction + existing verdicts
        idx = int(row["idx"])
        if idx in existing:
            label    = existing[idx]["prediction"]
            conf     = existing[idx]["confidence"]
            pred_idx = 1 if label == "BUY" else 0
        else:
            with torch.no_grad():
                logits, _, _ = model(ids, amask)
            probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            label    = "BUY" if pred_idx == 1 else "DON'T BUY"
            conf     = float(probs[pred_idx])

        results = {}

        # 1. Attention — reuse existing
        results["attention"] = existing.get(idx, {}).get("attention", ("ERROR", 0.0))

        # 2. Gradient x Input — NEW
        try:
            model.zero_grad()
            top3 = xai_grad_input(tok, model, text, ids, amask, pred_idx)
            results["grad_input"] = verdict_from_top3(top3, label)
        except Exception as e:
            results["grad_input"] = ("ERROR", 0.0)

        # 3. Integrated Gradients — reuse existing
        results["integ_grad"] = existing.get(idx, {}).get("integ_grad", ("ERROR", 0.0))

        # 4. GradCAM
        try:
            # need hidden state grad — re-enable grad on hidden layer output
            h_ref = [None]
            def fwd_hook(mod, inp, out):
                h_ref[0] = out[0]
                out[0].retain_grad()
                return out
            handle = model.base_model.encoder.layer[-1].register_forward_hook(fwd_hook)
            model.zero_grad()
            logits2, _, _ = model(ids, amask)
            logits2[0, pred_idx].backward()
            handle.remove()

            h     = h_ref[0]
            grads = h.grad
            weights = grads.mean(dim=-1)
            cam   = (weights * h.norm(dim=-1)).squeeze(0).detach().cpu().numpy()
            cam   = np.maximum(cam, 0)

            tokens  = tok.convert_ids_to_tokens(ids[0])
            mask_np = amask.cpu().numpy()[0].astype(bool)
            sents   = split_sentences(text)
            top3    = tokens_to_sentence_scores(tokens, cam, mask_np, sents)
            results["gradcam"] = verdict_from_top3(top3, label)
        except Exception as e:
            results["gradcam"] = ("ERROR", 0.0)

        # 5. Attention Rollout
        try:
            top3 = xai_rollout(tok, model, text, ids, amask)
            results["rollout"] = verdict_from_top3(top3, label)
        except Exception as e:
            results["rollout"] = ("ERROR", 0.0)

        true_label = existing.get(idx, {}).get("true_label", row.get("true_label", ""))
        records.append({
            "idx":        idx,
            "date":       str(row["date"])[:10],
            "company":    row.get("company", ""),
            "prediction": label,
            "true_label": true_label,
            "confidence": round(float(conf), 4),
            # verdicts
            "attention_verdict":  results["attention"][0],
            "grad_input_verdict": results["grad_input"][0],
            "integ_grad_verdict": results["integ_grad"][0],
            "gradcam_verdict":    results["gradcam"][0],
            "rollout_verdict":    results["rollout"][0],
            # alignment scores
            "attention_align":    results["attention"][1],
            "grad_input_align":   results["grad_input"][1],
            "integ_grad_align":   results["integ_grad"][1],
            "gradcam_align":      results["gradcam"][1],
            "rollout_align":      results["rollout"][1],
            # best method for this row
            "best_method": max(
                [("attention",  results["attention"][1]),
                 ("grad_input", results["grad_input"][1]),
                 ("integ_grad", results["integ_grad"][1]),
                 ("gradcam",    results["gradcam"][1]),
                 ("rollout",    results["rollout"][1])],
                key=lambda x: x[1]
            )[0],
        })

    out_df   = pd.DataFrame(records)
    out_path = ROOT / "Reports" / "XAI_Comparison_2025.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(out_df)} rows -> {out_path}")

    # ── summary ───────────────────────────────────────────────────────────────
    methods = ["attention", "grad_input", "integ_grad", "gradcam", "rollout"]
    order   = ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]

    print("\n" + "=" * 80)
    print("  XAI METHOD COMPARISON — 2025 (93 rows)")
    print("=" * 80)
    print(f"\n  {'Verdict':<12}", end="")
    for m in methods:
        print(f"  {m[:10]:>10}", end="")
    print()
    print("  " + "-" * 74)
    for v in order:
        print(f"  {v:<12}", end="")
        for m in methods:
            cnt = (out_df[f"{m}_verdict"] == v).sum()
            print(f"  {cnt:>10}", end="")
        print()

    print(f"\n  {'Avg align':<12}", end="")
    for m in methods:
        avg = out_df[f"{m}_align"].mean()
        print(f"  {avg:>10.4f}", end="")
    print()

    print(f"\n  {'% MISLEAD':<12}", end="")
    for m in methods:
        pct = (out_df[f"{m}_verdict"] == "MISLEADING").mean() * 100
        print(f"  {pct:>9.1f}%", end="")
    print()

    print(f"\n  Best method per row:")
    print(f"  {out_df['best_method'].value_counts().to_string()}")

    # write summary markdown
    _write_summary_md(out_df, methods, order,
                      ROOT / "Reports" / "XAI_Comparison_2025_Summary.md")
    print(f"\nSummary saved -> Reports/XAI_Comparison_2025_Summary.md")


def _write_summary_md(df, methods, order, path):
    lines = [
        "# XAI Algorithm Comparison — 2025 Test Rows",
        "",
        f"**Rows:** {len(df)}  |  **Date:** 2026-05-08  |  **Model:** FinBERT fine-tuned",
        "",
        "**Methods compared:**",
        "1. **Attention** — last-layer CLS attention row (baseline)",
        "2. **Gradient x Input** — gradient of logit × embedding (fast causal)",
        "3. **Integrated Gradients** — 50-step path integral from zero baseline",
        "4. **GradCAM** — gradient w.r.t. last hidden layer activations",
        "5. **Attention Rollout** — attention propagated through all 12 layers",
        "",
        "---",
        "",
        "## Verdict Distribution",
        "",
        "| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |",
        "|---------|-----------|-----------|-------------|---------|---------|",
    ]
    for v in order:
        row_cells = [v]
        for m in methods:
            cnt = (df[f"{m}_verdict"] == v).sum()
            row_cells.append(f"{cnt} ({cnt/len(df)*100:.0f}%)")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## Average Alignment Score (0=worst, 1=best)",
        "",
        "| Method | Avg Alignment | % Misleading |",
        "|--------|--------------|--------------|",
    ]
    for m in methods:
        avg = df[f"{m}_align"].mean()
        pct = (df[f"{m}_verdict"] == "MISLEADING").mean() * 100
        lines.append(f"| {m} | {avg:.4f} | {pct:.1f}% |")

    lines += [
        "",
        "## Best Method Per Row",
        "",
        "| Method | Times Best |",
        "|--------|-----------|",
    ]
    for m, cnt in df["best_method"].value_counts().items():
        lines.append(f"| {m} | {cnt} |")

    lines += [
        "",
        "## Per-Row Results",
        "",
        "| idx | Company | Signal | True | Conf | Attn | G×I | IG | CAM | Roll |",
        "|-----|---------|--------|------|------|------|-----|----|-----|------|",
    ]
    short = {"STRONG": "STR", "ADEQUATE": "ADQ", "WEAK": "WEK", "MISLEADING": "MIS", "ERROR": "ERR"}
    for _, r in df.iterrows():
        cells = [
            str(int(r["idx"])),
            r["company"][:18],
            r["prediction"],
            str(r["true_label"]),
            f"{r['confidence']:.0%}",
            short.get(r["attention_verdict"], "?"),
            short.get(r["grad_input_verdict"], "?"),
            short.get(r["integ_grad_verdict"], "?"),
            short.get(r["gradcam_verdict"], "?"),
            short.get(r["rollout_verdict"], "?"),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
