"""
XAI Threshold-Based Faithfulness — G×I, IG, GradCAM only
==========================================================
For the three independent (non-softmax) methods, instead of always picking
the top-3 sentences, select sentences whose normalised score exceeds a
threshold derived from the score distribution of that article.

Thresholds tried (all relative to that row's sentence-score distribution):
  - mean          : sentences above the average score
  - mean+0.5*std  : tighter, only clearly above-average sentences
  - mean+1.0*std  : strict, only the top outliers

For each threshold we recompute:
  Comprehensiveness = P_full(c) - P_removed(c)
  Sufficiency       = P_full(c) - P_only(c)
  Feature Removal   = |P_full(c) - P_removed(c)|

Results compared against the top-3 baseline from XAI_Faithfulness.csv.

Output:
  Reports/XAI_Threshold_Faithfulness.csv
  Reports/XAI_Threshold_Faithfulness_Report.md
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

IND_METHODS = ["grad_input", "integ_grad", "gradcam"]
SHORT = {"grad_input": "G×I", "integ_grad": "IG", "gradcam": "GradCAM"}

THRESHOLDS = {
    "mean":      lambda scores: np.mean(scores),
    "mean+0.5s": lambda scores: np.mean(scores) + 0.5 * np.std(scores),
    "mean+1.0s": lambda scores: np.mean(scores) + 1.0 * np.std(scores),
}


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


# ── helpers ───────────────────────────────────────────────────────────────────
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def encode(tok, text):
    enc = tok(text, max_length=512, truncation=True,
               padding="max_length", return_tensors="pt")
    return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


def all_sentence_scores(tokens, token_scores, mask_np, sentences):
    """Return (sentence, score) for every sentence, not just top-3."""
    if token_scores.max() > 0:
        token_scores = token_scores / token_scores.max()
    token_scores = token_scores * mask_np
    result = []
    for sent in sentences:
        sl = sent.lower()
        score = sum(
            float(token_scores[i])
            for i, t in enumerate(tokens)
            if t not in ("[CLS]", "[SEP]", "[PAD]")
            and t.replace("##", "").lower()
            and t.replace("##", "").lower() in sl
        )
        result.append((sent, score))
    return result


def get_prob(tok, model, text, pred_idx):
    text = text.strip()
    if not text:
        return 0.5
    enc   = tok(text, max_length=512, truncation=True,
                padding="max_length", return_tensors="pt")
    ids   = enc["input_ids"].to(DEVICE)
    amask = enc["attention_mask"].to(DEVICE)
    with torch.no_grad():
        logits, _, _ = model(ids, amask)
    return float(F.softmax(logits, dim=-1).cpu().numpy()[0][pred_idx])


def remove_sentences(full_text, sents):
    text = full_text
    for s in sents:
        s = str(s).strip()
        if s and s in text:
            text = text.replace(s, " ")
    return re.sub(r'\s{2,}', ' ', text).strip()


def only_sentences(sents):
    parts = [str(s).strip() for s in sents if str(s).strip()]
    return " ".join(parts)


# ── XAI: return all sentence scores ───────────────────────────────────────────
def gi_all_scores(tok, model, text, ids, amask, target):
    embeds = model.base_model.embeddings(ids).detach().requires_grad_(True)
    model.forward_from_embeds(embeds, amask)[0, target].backward()
    gi      = (embeds.grad * embeds).squeeze(0).norm(dim=-1).detach().cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return all_sentence_scores(tokens, gi, mask_np, split_sentences(text))


def ig_all_scores(tok, model, text, ids, amask, target):
    embeds   = model.base_model.embeddings(ids).detach()
    baseline = torch.zeros_like(embeds)
    grad_sum = torch.zeros_like(embeds)
    for alpha in torch.linspace(0, 1, IG_STEPS, device=DEVICE):
        interp = (baseline + alpha * (embeds - baseline)).requires_grad_(True)
        model.forward_from_embeds(interp, amask)[0, target].backward()
        grad_sum += interp.grad.detach()
    ig      = ((embeds - baseline) * (grad_sum / IG_STEPS)).squeeze(0).norm(dim=-1).cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return all_sentence_scores(tokens, ig, mask_np, split_sentences(text))


def gradcam_all_scores(tok, model, text, ids, amask, target):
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
    cam = np.maximum(
        (h.grad.mean(dim=-1) * h.norm(dim=-1)).squeeze(0).detach().cpu().numpy(), 0
    )
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return all_sentence_scores(tokens, cam, mask_np, split_sentences(text))


XAI_FN = {
    "grad_input": gi_all_scores,
    "integ_grad": ig_all_scores,
    "gradcam":    gradcam_all_scores,
}


# ── faithfulness for a given sentence selection ───────────────────────────────
def faithfulness(tok, model, full_text, selected_sents, pred_idx, p_full):
    p_only    = get_prob(tok, model, only_sentences(selected_sents), pred_idx)
    p_removed = get_prob(tok, model, remove_sentences(full_text, selected_sents), pred_idx)
    comp  = round(p_full - p_removed, 4)
    suff  = round(p_full - p_only,    4)
    fr    = round(abs(p_full - p_removed), 4)
    return comp, suff, fr, p_only, p_removed, len(selected_sents)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    inv_path    = ROOT / "Reports" / "XAI_Full_Investigation.csv"
    text_path   = ROOT / "Reports" / "Detailed_Test_Predictions.csv"
    base_path   = ROOT / "Reports" / "XAI_Faithfulness.csv"
    out_csv     = ROOT / "Reports" / "XAI_Threshold_Faithfulness.csv"
    out_md      = ROOT / "Reports" / "XAI_Threshold_Faithfulness_Report.md"

    inv_df  = pd.read_csv(inv_path)
    text_df = pd.read_csv(text_path)
    base_df = pd.read_csv(base_path)

    text_lookup = dict(zip(text_df.index, text_df["text"]))

    tok, model = load_model()
    n = len(inv_df)
    records = []

    for i, row in inv_df.iterrows():
        idx        = row["idx"]
        full_text  = str(text_lookup.get(idx, ""))
        prediction = row["prediction"]
        pred_idx   = 0 if prediction == "BUY" else 1
        p_full     = float(base_df.loc[base_df["idx"] == idx, "p_full"].values[0])

        ids, amask = encode(tok, full_text)

        rec = {"idx": idx, "date": row["date"], "company": row["company"],
               "prediction": prediction, "true_label": row["true_label"],
               "correct": row["correct"], "p_full": p_full}

        for m in IND_METHODS:
            scored = XAI_FN[m](tok, model, full_text, ids, amask, pred_idx)

            if not scored:
                for tname in THRESHOLDS:
                    for key in ["comp","suff","fr","p_only","p_removed","n_sents"]:
                        rec[f"{m}_{tname}_{key}"] = np.nan
                continue

            scores = [s for _, s in scored]
            for tname, thresh_fn in THRESHOLDS.items():
                threshold = thresh_fn(scores)
                selected  = [sent for sent, sc in scored if sc >= threshold]
                if not selected:
                    # fallback: highest-scoring sentence
                    selected = [scored[0][0]]

                comp, suff, fr, p_only, p_removed, n_s = faithfulness(
                    tok, model, full_text, selected, pred_idx, p_full
                )
                rec[f"{m}_{tname}_comp"]     = comp
                rec[f"{m}_{tname}_suff"]     = suff
                rec[f"{m}_{tname}_fr"]       = fr
                rec[f"{m}_{tname}_p_only"]   = p_only
                rec[f"{m}_{tname}_p_removed"]= p_removed
                rec[f"{m}_{tname}_n_sents"]  = n_s

        records.append(rec)
        if (i + 1) % 10 == 1:
            print(f"  [{i+1}/{n}] {row['company']}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(out_df)} rows -> {out_csv}")

    # ── report ────────────────────────────────────────────────────────────────
    lines = [
        "# XAI Threshold-Based Faithfulness — G×I, IG, GradCAM",
        "",
        f"**Rows:** {len(out_df)}  |  **Methods:** G×I, IG, GradCAM (independent scoring only)",
        "",
        "For each method, sentences are selected by threshold on their normalised score",
        "rather than always taking the top-3.",
        "",
        "| Threshold | Rule |",
        "|-----------|------|",
        "| **top-3 (baseline)** | Always the 3 highest-scoring sentences |",
        "| **mean** | All sentences scoring >= mean of all sentence scores |",
        "| **mean+0.5s** | All sentences scoring >= mean + 0.5 × std |",
        "| **mean+1.0s** | All sentences scoring >= mean + 1.0 × std (strictest) |",
        "",
        "---",
        "",
        "## 1. Average Number of Sentences Selected",
        "",
        "| Method | top-3 | mean | mean+0.5s | mean+1.0s |",
        "|--------|-------|------|-----------|-----------|",
    ]
    for m in IND_METHODS:
        row_parts = [SHORT[m], "3.0"]
        for tname in THRESHOLDS:
            avg_n = out_df[f"{m}_{tname}_n_sents"].mean()
            row_parts.append(f"{avg_n:.1f}")
        lines.append("| " + " | ".join(row_parts) + " |")

    lines += [
        "",
        "---",
        "",
        "## 2. Comprehensiveness: Threshold vs Top-3",
        "",
        "Higher = removing selected sentences hurts model confidence more.",
        "",
        "| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |",
        "|--------|-----------------|------|-----------|-----------|------|",
    ]
    for m in IND_METHODS:
        base_comp = base_df[f"{m}_comprehensiveness"].mean()
        vals = {tname: out_df[f"{m}_{tname}_comp"].mean() for tname in THRESHOLDS}
        all_vals = {"top-3": base_comp, **vals}
        best = max(all_vals, key=all_vals.get)
        row_parts = [
            SHORT[m],
            f"{base_comp:+.4f}",
            f"{vals['mean']:+.4f}",
            f"{vals['mean+0.5s']:+.4f}",
            f"{vals['mean+1.0s']:+.4f}",
            f"**{best}**",
        ]
        lines.append("| " + " | ".join(row_parts) + " |")

    lines += [
        "",
        "## 3. Sufficiency: Threshold vs Top-3",
        "",
        "Closer to 0 = selected sentences alone reproduce full-article prediction better.",
        "",
        "| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |",
        "|--------|-----------------|------|-----------|-----------|------|",
    ]
    for m in IND_METHODS:
        base_suff = base_df[f"{m}_sufficiency"].mean()
        vals = {tname: out_df[f"{m}_{tname}_suff"].mean() for tname in THRESHOLDS}
        all_vals = {"top-3": abs(base_suff), **{k: abs(v) for k, v in vals.items()}}
        best = min(all_vals, key=all_vals.get)
        row_parts = [
            SHORT[m],
            f"{base_suff:+.4f}",
            f"{vals['mean']:+.4f}",
            f"{vals['mean+0.5s']:+.4f}",
            f"{vals['mean+1.0s']:+.4f}",
            f"**{best}** (|{all_vals[best]:.4f}|)",
        ]
        lines.append("| " + " | ".join(row_parts) + " |")

    lines += [
        "",
        "## 4. Feature Removal: Threshold vs Top-3",
        "",
        "Higher = larger absolute confidence change when sentences are removed.",
        "",
        "| Method | top-3 (baseline) | mean | mean+0.5s | mean+1.0s | Best |",
        "|--------|-----------------|------|-----------|-----------|------|",
    ]
    for m in IND_METHODS:
        base_fr = base_df[f"{m}_feature_removal"].mean()
        vals = {tname: out_df[f"{m}_{tname}_fr"].mean() for tname in THRESHOLDS}
        all_vals = {"top-3": base_fr, **vals}
        best = max(all_vals, key=all_vals.get)
        row_parts = [
            SHORT[m],
            f"{base_fr:.4f}",
            f"{vals['mean']:.4f}",
            f"{vals['mean+0.5s']:.4f}",
            f"{vals['mean+1.0s']:.4f}",
            f"**{best}**",
        ]
        lines.append("| " + " | ".join(row_parts) + " |")

    lines += [
        "",
        "---",
        "",
        "## 5. Full Summary Table (all metrics, all thresholds)",
        "",
        "| Method | Threshold | Avg N sents | Comp | Suff | FR |",
        "|--------|-----------|-------------|------|------|----|",
    ]
    for m in IND_METHODS:
        # baseline top-3 row
        bc = base_df[f"{m}_comprehensiveness"].mean()
        bs = base_df[f"{m}_sufficiency"].mean()
        bf = base_df[f"{m}_feature_removal"].mean()
        lines.append(f"| {SHORT[m]} | top-3 (baseline) | 3.0 | {bc:+.4f} | {bs:+.4f} | {bf:.4f} |")
        for tname in THRESHOLDS:
            n_s  = out_df[f"{m}_{tname}_n_sents"].mean()
            comp = out_df[f"{m}_{tname}_comp"].mean()
            suff = out_df[f"{m}_{tname}_suff"].mean()
            fr   = out_df[f"{m}_{tname}_fr"].mean()
            lines.append(f"| {SHORT[m]} | {tname} | {n_s:.1f} | {comp:+.4f} | {suff:+.4f} | {fr:.4f} |")
        lines.append("| | | | | | |")

    lines += [
        "",
        "---",
        "",
        "## 6. Comprehensiveness Distribution by Threshold",
        "",
        "% of rows where comprehensiveness > 0 (removing selected sentences hurts the model).",
        "",
        "| Method | Threshold | % Comp > 0 | % Comp > 0.05 | % Comp > 0.10 |",
        "|--------|-----------|------------|---------------|---------------|",
    ]
    for m in IND_METHODS:
        # baseline
        bc = base_df[f"{m}_comprehensiveness"]
        lines.append(
            f"| {SHORT[m]} | top-3 | {(bc>0).mean()*100:.1f}% | "
            f"{(bc>0.05).mean()*100:.1f}% | {(bc>0.10).mean()*100:.1f}% |"
        )
        for tname in THRESHOLDS:
            col = out_df[f"{m}_{tname}_comp"]
            lines.append(
                f"| {SHORT[m]} | {tname} | {(col>0).mean()*100:.1f}% | "
                f"{(col>0.05).mean()*100:.1f}% | {(col>0.10).mean()*100:.1f}% |"
            )
        lines.append("| | | | | | |")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved -> {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
