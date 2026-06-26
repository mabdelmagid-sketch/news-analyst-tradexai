"""
Full XAI Investigation — 2025 Rows
====================================
Runs all 5 XAI methods, stores sentences, then computes:

  Per-method metrics:
    - Verdict distribution (STRONG / ADEQUATE / WEAK / MISLEADING)
    - Alignment score (keyword direction match)
    - Directional consistency (do all 3 sentences agree?)
    - Sentence overlap between methods (are they selecting same sentences?)

  Per-sentence informativeness metrics:
    - Financial figure density (numbers, %, EGP/USD amounts)
    - Specificity score (concrete vs. vague language)
    - Keyword richness (total financial keywords)
    - Length (proxy for substance)

  Ground truth analysis:
    - For MISLEADING rows: was the model prediction correct?
    - Does XAI quality predict model accuracy?
    - Correct vs. incorrect predictions: which XAI method tracks them better?

Output:
  Reports/XAI_Full_Investigation.csv
  Reports/XAI_Full_Investigation_Report.md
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
IG_STEPS = 50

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
    "deteriorat","slump","contraction","reduced","decreased",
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
        return self.classifier(out.last_hidden_state[:, 0, :])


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


# ── core helpers ──────────────────────────────────────────────────────────────
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def encode(tok, text):
    enc = tok(text, max_length=512, truncation=True,
               padding="max_length", return_tensors="pt")
    return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


def scores_to_top3(tokens, token_scores, mask_np, sentences):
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


# ── XAI methods ───────────────────────────────────────────────────────────────
def xai_attention(tok, model, text, ids, amask):
    with torch.no_grad():
        _, attentions, _ = model(ids, amask)
    cls_row = attentions[-1].squeeze(0).mean(dim=0)[0].cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return scores_to_top3(tokens, cls_row, mask_np, split_sentences(text))


def xai_grad_input(tok, model, text, ids, amask, target):
    embeds = model.base_model.embeddings(ids).detach().requires_grad_(True)
    model.forward_from_embeds(embeds, amask)[0, target].backward()
    gi = (embeds.grad * embeds).squeeze(0).norm(dim=-1).detach().cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return scores_to_top3(tokens, gi, mask_np, split_sentences(text))


def xai_integrated_gradients(tok, model, text, ids, amask, target):
    embeds   = model.base_model.embeddings(ids).detach()
    baseline = torch.zeros_like(embeds)
    grad_sum = torch.zeros_like(embeds)
    for alpha in torch.linspace(0, 1, IG_STEPS, device=DEVICE):
        interp = (baseline + alpha * (embeds - baseline)).requires_grad_(True)
        model.forward_from_embeds(interp, amask)[0, target].backward()
        grad_sum += interp.grad.detach()
    ig = ((embeds - baseline) * (grad_sum / IG_STEPS)).squeeze(0).norm(dim=-1).cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return scores_to_top3(tokens, ig, mask_np, split_sentences(text))


def xai_gradcam(tok, model, text, ids, amask, target):
    h_ref = [None]
    def hook(mod, inp, out):
        h_ref[0] = out[0]
        out[0].retain_grad()
    handle = model.base_model.encoder.layer[-1].register_forward_hook(hook)
    model.zero_grad()
    logits, _, _ = model(ids, amask)
    logits[0, target].backward()
    handle.remove()
    h   = h_ref[0]
    cam = np.maximum((h.grad.mean(dim=-1) * h.norm(dim=-1)).squeeze(0).detach().cpu().numpy(), 0)
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return scores_to_top3(tokens, cam, mask_np, split_sentences(text))


def xai_rollout(tok, model, text, ids, amask):
    with torch.no_grad():
        _, attentions, _ = model(ids, amask)
    seq = ids.shape[1]
    rollout = torch.eye(seq, device=DEVICE)
    for attn in attentions:
        avg = attn.squeeze(0).mean(dim=0)
        aug = avg + torch.eye(seq, device=DEVICE)
        aug = aug / aug.sum(dim=-1, keepdim=True)
        rollout = aug @ rollout
    cls_row = rollout[0].cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return scores_to_top3(tokens, cls_row, mask_np, split_sentences(text))


# ── informativeness metrics ───────────────────────────────────────────────────
def informativeness(sentence):
    """
    Score how financially informative a sentence is (0-1).
    Measures: numerical density, % figures, currency mentions, keyword richness.
    """
    s = sentence
    words = s.split()
    n_words = max(len(words), 1)

    # count concrete financial signals
    nums      = len(re.findall(r'\b\d[\d,.]*\b', s))           # any number
    pcts      = len(re.findall(r'\d[\d,.]*\s*%', s))           # percentages
    currency  = len(re.findall(r'EGP|USD|\$|OMR|billion|million|trillion', s, re.I))
    kw_total  = sum(1 for k in POSITIVE_KW + NEGATIVE_KW if k in s.lower())

    # figure density (weighted)
    fig_density  = (nums + 2 * pcts + 2 * currency) / n_words
    kw_density   = kw_total / n_words

    # length bonus (longer sentences = more context, up to 50 words)
    length_score = min(n_words / 50, 1.0)

    score = 0.4 * min(fig_density * 5, 1.0) + 0.3 * min(kw_density * 10, 1.0) + 0.3 * length_score
    return round(score, 4), nums, pcts, currency, kw_total


def directional_consistency(top3, prediction):
    """Do all 3 sentences point in the same direction as the prediction?"""
    aligns = [kw_alignment(s, prediction) for s, _ in top3]
    if not aligns:
        return 0.0
    # all same side of 0.5?
    above = sum(1 for a in aligns if a > 0.5)
    below = sum(1 for a in aligns if a < 0.5)
    return round(max(above, below) / len(aligns), 4)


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
        return "STRONG", round(avg, 4)
    elif avg >= 0.55:
        return "ADEQUATE", round(avg, 4)
    elif avg >= 0.40:
        return "WEAK", round(avg, 4)
    else:
        return "MISLEADING", round(avg, 4)


def jaccard(s1_list, s2_list):
    """Sentence-level Jaccard overlap between two top-3 lists."""
    set1 = set(s[:60] for s, _ in s1_list)
    set2 = set(s[:60] for s, _ in s2_list)
    if not set1 and not set2:
        return 1.0
    return round(len(set1 & set2) / len(set1 | set2), 4)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    xai_df  = pd.read_csv(ROOT / "Reports" / "XAI_Full_TestSet_Evaluation.csv")
    text_df = pd.read_csv(ROOT / "Reports" / "Detailed_Test_Predictions.csv")
    text_df = text_df.reset_index().rename(columns={"index": "idx"})
    df = xai_df.merge(text_df[["idx", "text"]], on="idx", how="left")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_2025 = df[df["date"].dt.year == 2025].copy().reset_index(drop=True)
    print(f"2025 rows: {len(df_2025)}")

    tok, model = load_model()
    records = []
    METHODS = ["attention", "grad_input", "integ_grad", "gradcam", "rollout"]

    for i, row in df_2025.iterrows():
        if i % 10 == 0:
            print(f"  [{i+1}/{len(df_2025)}] {row.get('company','')}")

        text = str(row.get("text", "")).strip()
        if not text or text == "nan":
            continue

        ids, amask = encode(tok, text)

        with torch.no_grad():
            logits, _, _ = model(ids, amask)
        probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        label    = "BUY" if pred_idx == 1 else "DON'T BUY"
        conf     = float(probs[pred_idx])
        true_lbl = int(row.get("true_label", -1))
        correct  = int(label == ("BUY" if true_lbl == 1 else "DON'T BUY"))

        # run all 5 methods
        top3s = {}
        try:
            top3s["attention"] = xai_attention(tok, model, text, ids, amask)
        except:
            top3s["attention"] = []

        try:
            model.zero_grad()
            top3s["grad_input"] = xai_grad_input(tok, model, text, ids, amask, pred_idx)
        except:
            top3s["grad_input"] = []

        try:
            model.zero_grad()
            top3s["integ_grad"] = xai_integrated_gradients(tok, model, text, ids, amask, pred_idx)
        except:
            top3s["integ_grad"] = []

        try:
            model.zero_grad()
            top3s["gradcam"] = xai_gradcam(tok, model, text, ids, amask, pred_idx)
        except:
            top3s["gradcam"] = []

        try:
            top3s["rollout"] = xai_rollout(tok, model, text, ids, amask)
        except:
            top3s["rollout"] = []

        rec = {
            "idx":        int(row["idx"]),
            "date":       str(row["date"])[:10],
            "company":    row.get("company", ""),
            "prediction": label,
            "true_label": true_lbl,
            "correct":    correct,
            "confidence": round(conf, 4),
        }

        # per-method metrics
        for m in METHODS:
            top3 = top3s[m]
            v, align = verdict_from_top3(top3, label)
            dc = directional_consistency(top3, label)

            # informativeness of top-3
            info_scores = [informativeness(s)[0] for s, _ in top3] if top3 else [0]
            avg_info    = round(np.mean(info_scores), 4)

            # per-sentence raw metrics (avg across top-3)
            fig_counts  = [informativeness(s)[1] + informativeness(s)[2] * 2 for s, _ in top3] if top3 else [0]
            kw_counts   = [informativeness(s)[4] for s, _ in top3] if top3 else [0]

            rec[f"{m}_verdict"]    = v
            rec[f"{m}_align"]      = align
            rec[f"{m}_dc"]         = dc       # directional consistency
            rec[f"{m}_info"]       = avg_info # avg informativeness
            rec[f"{m}_fig_density"]= round(np.mean(fig_counts), 4)
            rec[f"{m}_kw_richness"]= round(np.mean(kw_counts), 4)
            rec[f"{m}_sent1"]      = top3[0][0] if len(top3) > 0 else ""
            rec[f"{m}_sent2"]      = top3[1][0] if len(top3) > 1 else ""
            rec[f"{m}_sent3"]      = top3[2][0] if len(top3) > 2 else ""

        # pairwise Jaccard overlap between methods
        rec["jaccard_attn_gi"]   = jaccard(top3s["attention"],  top3s["grad_input"])
        rec["jaccard_attn_ig"]   = jaccard(top3s["attention"],  top3s["integ_grad"])
        rec["jaccard_attn_cam"]  = jaccard(top3s["attention"],  top3s["gradcam"])
        rec["jaccard_attn_roll"] = jaccard(top3s["attention"],  top3s["rollout"])
        rec["jaccard_cam_ig"]    = jaccard(top3s["gradcam"],     top3s["integ_grad"])
        rec["jaccard_cam_roll"]  = jaccard(top3s["gradcam"],     top3s["rollout"])

        # best method = highest alignment
        rec["best_method"] = max(METHODS, key=lambda m: rec[f"{m}_align"])

        records.append(rec)

    out_df = pd.DataFrame(records)
    out_path = ROOT / "Reports" / "XAI_Full_Investigation.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved {len(out_df)} rows -> {out_path}")

    _write_report(out_df, METHODS, ROOT / "Reports" / "XAI_Full_Investigation_Report.md")
    print("Report saved -> Reports/XAI_Full_Investigation_Report.md")


def _write_report(df, METHODS, path):
    order = ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]
    short = {"attention": "Attn", "grad_input": "G×I", "integ_grad": "IG",
             "gradcam": "CAM", "rollout": "Roll"}

    lines = [
        "# XAI Full Investigation Report — 2025 Test Rows",
        "",
        f"**Rows:** {len(df)}  |  **Model:** FinBERT fine-tuned (return-aware)  |  **Date:** 2026-05-08",
        "",
        "---",
        "",
        "## 1. Verdict Distribution",
        "",
        "| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |",
        "|---------|-----------|-----------|-------------|---------|---------|",
    ]
    for v in order:
        cells = [v]
        for m in METHODS:
            cnt = (df[f"{m}_verdict"] == v).sum()
            cells.append(f"{cnt} ({cnt/len(df)*100:.0f}%)")
        lines.append("| " + " | ".join(cells) + " |")

    # ── metric table ──────────────────────────────────────────────────────────
    lines += [
        "",
        "## 2. XAI Quality Metrics (avg across 93 rows)",
        "",
        "| Metric | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |",
        "|--------|-----------|-----------|-------------|---------|---------|",
    ]
    metric_labels = [
        ("Alignment score",    "_align"),
        ("Directional consistency", "_dc"),
        ("Informativeness",    "_info"),
        ("Figure density",     "_fig_density"),
        ("Keyword richness",   "_kw_richness"),
        ("% Misleading",       None),
    ]
    for label, suffix in metric_labels:
        cells = [label]
        for m in METHODS:
            if suffix:
                val = df[f"{m}{suffix}"].mean()
                cells.append(f"{val:.4f}")
            else:
                pct = (df[f"{m}_verdict"] == "MISLEADING").mean() * 100
                cells.append(f"{pct:.1f}%")
        lines.append("| " + " | ".join(cells) + " |")

    # ── informativeness vs alignment ──────────────────────────────────────────
    lines += [
        "",
        "## 3. Informativeness vs. Alignment",
        "",
        "> **Key question:** Do more informative sentences also align better with the signal?",
        "",
    ]
    for m in METHODS:
        corr = df[f"{m}_info"].corr(df[f"{m}_align"])
        lines.append(f"- **{short[m]}**: Pearson r = {corr:.4f} (informativeness vs alignment)")

    lines += [
        "",
        "> A low or negative correlation means: informative sentences are NOT the ones that",
        "> match the signal direction — the XAI is highlighting rich content that contradicts the prediction.",
        "",
    ]

    # ── ground truth analysis ─────────────────────────────────────────────────
    correct   = df[df["correct"] == 1]
    incorrect = df[df["correct"] == 0]
    lines += [
        "## 4. Ground Truth Analysis",
        "",
        f"- Correct predictions: **{len(correct)}** / {len(df)} ({len(correct)/len(df)*100:.1f}%)",
        f"- Incorrect predictions: **{len(incorrect)}** / {len(df)} ({len(incorrect)/len(df)*100:.1f}%)",
        "",
        "### XAI Quality When Prediction is CORRECT vs INCORRECT",
        "",
        "| Metric | Correct Predictions | Incorrect Predictions | Difference |",
        "|--------|--------------------|-----------------------|------------|",
    ]
    for m in METHODS:
        c_align = correct[f"{m}_align"].mean()
        i_align = incorrect[f"{m}_align"].mean()
        diff    = c_align - i_align
        lines.append(f"| {short[m]} alignment | {c_align:.4f} | {i_align:.4f} | {diff:+.4f} |")

    # MISLEADING breakdown by correctness
    lines += [
        "",
        "### When XAI is MISLEADING — Was the Model Right or Wrong?",
        "",
        "| Method | Misleading+Correct | Misleading+Wrong | % Wrong when Misleading |",
        "|--------|-------------------|-----------------|------------------------|",
    ]
    for m in METHODS:
        mis = df[df[f"{m}_verdict"] == "MISLEADING"]
        m_correct   = (mis["correct"] == 1).sum()
        m_incorrect = (mis["correct"] == 0).sum()
        pct_wrong   = m_incorrect / max(len(mis), 1) * 100
        lines.append(f"| {short[m]} | {m_correct} | {m_incorrect} | {pct_wrong:.1f}% |")

    lines += [
        "",
        "> **If % wrong when misleading is HIGH**: the XAI selected sentences supporting the",
        "> CORRECT answer that the model got WRONG — meaning the model ignored its own evidence.",
        "",
        "> **If % wrong when misleading is LOW**: the model was right even though XAI looks bad",
        "> — the model learned a counterintuitive pattern (e.g., 'sell the news').",
        "",
    ]

    # Full cross-tab: all 4 verdicts x correct/wrong
    lines += [
        "",
        "### Full Cross-Tab: All Verdict Categories vs Model Correctness",
        "",
        "| Method | Verdict | Correct | Wrong | Total | % Correct |",
        "|--------|---------|---------|-------|-------|-----------|",
    ]
    for m in METHODS:
        for verdict in ["STRONG", "ADEQUATE", "WEAK", "MISLEADING"]:
            sub = df[df[f"{m}_verdict"] == verdict]
            n_correct = (sub["correct"] == 1).sum()
            n_wrong   = (sub["correct"] == 0).sum()
            total     = len(sub)
            pct_c     = n_correct / max(total, 1) * 100
            lines.append(f"| {short[m]} | {verdict} | {n_correct} | {n_wrong} | {total} | {pct_c:.1f}% |")
        lines.append(f"| | | | | | |")

    # ── sentence overlap ───────────────────────────────────────────────────────
    lines += [
        "",
        "## 5. Sentence Overlap Between Methods (avg Jaccard)",
        "",
        "| Pair | Avg Jaccard | Interpretation |",
        "|------|-------------|----------------|",
    ]
    pairs = [
        ("jaccard_attn_gi",   "Attention vs Grad×Input"),
        ("jaccard_attn_ig",   "Attention vs Integ Grads"),
        ("jaccard_attn_cam",  "Attention vs GradCAM"),
        ("jaccard_attn_roll", "Attention vs Rollout"),
        ("jaccard_cam_ig",    "GradCAM vs Integ Grads"),
        ("jaccard_cam_roll",  "GradCAM vs Rollout"),
    ]
    for col, label in pairs:
        avg = df[col].mean()
        if avg > 0.6:
            interp = "Very similar selections"
        elif avg > 0.3:
            interp = "Moderate overlap"
        else:
            interp = "Very different selections"
        lines.append(f"| {label} | {avg:.4f} | {interp} |")

    # ── per-method MISLEADING deep dive ──────────────────────────────────────
    lines += [
        "",
        "## 6. MISLEADING Deep Dive — What Sentences Were Selected?",
        "",
        "Showing the most glaring MISLEADING cases per method (where all 3 sentences contradict the signal):",
        "",
    ]
    for m in METHODS:
        mis_rows = df[(df[f"{m}_verdict"] == "MISLEADING") & (df[f"{m}_align"] < 0.20)].head(3)
        if len(mis_rows) == 0:
            continue
        lines.append(f"### {short[m]} — Worst Cases")
        lines.append("")
        for _, r in mis_rows.iterrows():
            true_lbl = "BUY" if r['true_label']==1 else "DONT_BUY"
            corr_str = "correct" if r['correct']==1 else "WRONG"
            lines += [
                f"**idx {r['idx']} - {r['company']} - {r['prediction']} "
                f"(true: {true_lbl}, model {corr_str})**",
                f"- {str(r[f'{m}_sent1'])[:120]}",
                f"- {str(r[f'{m}_sent2'])[:120]}",
                f"- {str(r[f'{m}_sent3'])[:120]}",
                "",
            ]

    # ── best method per row ────────────────────────────────────────────────────
    lines += [
        "## 7. Best Method Per Row",
        "",
        "| Method | Times Best (highest alignment) |",
        "|--------|-------------------------------|",
    ]
    for m, cnt in df["best_method"].value_counts().items():
        lines.append(f"| {short.get(m, m)} | {cnt} |")

    # ── full per-row table ────────────────────────────────────────────────────
    lines += [
        "",
        "## 8. Full Per-Row Results",
        "",
        "Legend: STR=STRONG, ADQ=ADEQUATE, WEK=WEAK, MIS=MISLEADING",
        "",
        "| idx | Date | Company | Signal | True | Correct | Conf | Attn | G×I | IG | CAM | Roll | Best | Attn Info | CAM Info |",
        "|-----|------|---------|--------|------|---------|------|------|-----|----|-----|------|------|-----------|----------|",
    ]
    sv = {"STRONG": "STR", "ADEQUATE": "ADQ", "WEAK": "WEK", "MISLEADING": "MIS", "ERROR": "ERR"}
    for _, r in df.iterrows():
        true_str = "BUY" if r["true_label"] == 1 else "DNB"
        cor_str  = "YES" if r["correct"] == 1 else "NO"
        cells = [
            str(int(r["idx"])),
            str(r["date"])[:10],
            r["company"][:18],
            r["prediction"],
            true_str,
            cor_str,
            f"{r['confidence']:.0%}",
            sv.get(r["attention_verdict"], "?"),
            sv.get(r["grad_input_verdict"], "?"),
            sv.get(r["integ_grad_verdict"], "?"),
            sv.get(r["gradcam_verdict"], "?"),
            sv.get(r["rollout_verdict"], "?"),
            short.get(r["best_method"], r["best_method"]),
            f"{r['attention_info']:.2f}",
            f"{r['gradcam_info']:.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
