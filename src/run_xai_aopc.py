"""
AOPC — Area Over the Perturbation Curve
========================================
Standard XAI faithfulness metric from the ERASER benchmark (DeYoung et al., 2020).

Your idea: instead of just measuring sufficiency with top-3 sentences, measure it
at every rank level iteratively — rank_1 (top-1 sentence only), rank_2 (top-2),
rank_3 (top-3), rank_4 (top-4)... and compute the area under that curve.

Two curves per method per row:

  DELETION curve (Comprehensiveness at each rank):
    Step 1: remove top-1 sentence  → measure confidence drop
    Step 2: remove top-2 sentences → measure confidence drop
    Step 3: remove top-3 sentences → measure confidence drop
    ...
    AOPC_deletion = average drop across all steps
    Higher = sentences were genuinely important (fixes low comprehensiveness problem)

  INSERTION curve (Sufficiency at each rank):
    Step 1: feed only top-1 sentence  → measure confidence
    Step 2: feed only top-2 sentences → measure confidence
    Step 3: feed only top-3 sentences → measure confidence
    ...
    AOPC_insertion = average |P_full - P_only_k| across all steps
    Lower = sentences alone quickly reproduce the full prediction

For independent methods (G×I, IG, GradCAM) we have ALL sentence scores,
so we can go beyond rank-3. For attention/rollout we use the stored top-3 order.

Output:
  Reports/XAI_AOPC.csv
  Reports/XAI_AOPC_Report.md
"""

import os, re, sys, warnings
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from transformers import BertModel, BertTokenizerFast, logging as hf_logging

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

ROOT    = Path(__file__).parent
WEIGHTS = ROOT / "finetuned_sentiment_model.pth"
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    import gc; gc.collect()
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IG_STEPS = 50

METHODS = ["attention", "grad_input", "integ_grad", "gradcam", "rollout"]
SHORT   = {"attention":"Attn","grad_input":"G×I","integ_grad":"IG",
           "gradcam":"GradCAM","rollout":"Rollout"}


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
    tok  = BertTokenizerFast.from_pretrained("ProsusAI/finbert")
    base = BertModel.from_pretrained("ProsusAI/finbert")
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
    return " ".join(str(s).strip() for s in sents
                    if str(s).strip() and str(s) != "nan")


# ── XAI: all sentence scores ───────────────────────────────────────────────────
def token_scores_to_sentence_scores(tokens, token_scores, mask_np, sentences):
    if token_scores.max() > 0:
        token_scores = token_scores / token_scores.max()
    token_scores = token_scores * mask_np
    result = []
    for sent in sentences:
        sl = sent.lower()
        score = sum(
            float(token_scores[i])
            for i, t in enumerate(tokens)
            if t not in ("[CLS]","[SEP]","[PAD]")
            and t.replace("##","").lower()
            and t.replace("##","").lower() in sl
        )
        result.append((sent, score))
    return sorted(result, key=lambda x: x[1], reverse=True)


def get_all_scores_attention(tok, model, text, ids, amask):
    with torch.no_grad():
        _, attentions, _ = model(ids, amask)
    cls_row = attentions[-1].squeeze(0).mean(dim=0)[0].cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return token_scores_to_sentence_scores(tokens, cls_row, mask_np, split_sentences(text))


def get_all_scores_gi(tok, model, text, ids, amask, target):
    embeds = model.base_model.embeddings(ids).detach().requires_grad_(True)
    model.forward_from_embeds(embeds, amask)[0, target].backward()
    gi      = (embeds.grad * embeds).squeeze(0).norm(dim=-1).detach().cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return token_scores_to_sentence_scores(tokens, gi, mask_np, split_sentences(text))


def get_all_scores_ig(tok, model, text, ids, amask, target):
    embeds   = model.base_model.embeddings(ids).detach()
    baseline = torch.zeros_like(embeds)
    grad_sum = torch.zeros_like(embeds)
    for alpha in torch.linspace(0, 1, IG_STEPS, device=DEVICE):
        interp = (baseline + alpha*(embeds-baseline)).requires_grad_(True)
        model.forward_from_embeds(interp, amask)[0, target].backward()
        grad_sum += interp.grad.detach()
    ig      = ((embeds-baseline)*(grad_sum/IG_STEPS)).squeeze(0).norm(dim=-1).cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return token_scores_to_sentence_scores(tokens, ig, mask_np, split_sentences(text))


def get_all_scores_gradcam(tok, model, text, ids, amask, target):
    h_ref = [None]
    def hook(mod, inp, out):
        h_ref[0] = out[0]; out[0].retain_grad()
    handle = model.base_model.encoder.layer[-1].register_forward_hook(hook)
    model.zero_grad()
    logits, _, _ = model(ids, amask)
    logits[0, target].backward()
    handle.remove()
    h   = h_ref[0]
    cam = np.maximum(
        (h.grad.mean(dim=-1)*h.norm(dim=-1)).squeeze(0).detach().cpu().numpy(), 0
    )
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return token_scores_to_sentence_scores(tokens, cam, mask_np, split_sentences(text))


def get_all_scores_rollout(tok, model, text, ids, amask):
    with torch.no_grad():
        _, attentions, _ = model(ids, amask)
    seq     = ids.shape[1]
    rollout = torch.eye(seq, device=DEVICE)
    for attn in attentions:
        avg = attn.squeeze(0).mean(dim=0)
        aug = avg + torch.eye(seq, device=DEVICE)
        aug = aug / aug.sum(dim=-1, keepdim=True)
        rollout = aug @ rollout
    cls_row = rollout[0].cpu().numpy()
    tokens  = tok.convert_ids_to_tokens(ids[0])
    mask_np = amask.cpu().numpy()[0].astype(bool)
    return token_scores_to_sentence_scores(tokens, cls_row, mask_np, split_sentences(text))


XAI_FNS = {
    "attention": lambda tok, model, text, ids, amask, t: get_all_scores_attention(tok, model, text, ids, amask),
    "grad_input": get_all_scores_gi,
    "integ_grad": get_all_scores_ig,
    "gradcam":    get_all_scores_gradcam,
    "rollout":    lambda tok, model, text, ids, amask, t: get_all_scores_rollout(tok, model, text, ids, amask),
}


# ── AOPC computation ──────────────────────────────────────────────────────────
def compute_aopc(tok, model, full_text, ranked_sents, pred_idx, p_full, max_k=5):
    """
    Compute deletion and insertion curves up to rank max_k.

    deletion[k]  = p_full - p(full text minus top-k sentences)   higher = more important
    insertion[k] = |p_full - p(only top-k sentences)|            lower  = more sufficient

    Returns:
      del_curve  : list of length max_k
      ins_curve  : list of length max_k
      aopc_del   : mean of del_curve  (higher = better comprehensiveness)
      aopc_ins   : mean of ins_curve  (lower  = better sufficiency)
    """
    n = min(max_k, len(ranked_sents))
    del_curve = []
    ins_curve = []

    for k in range(1, n + 1):
        top_k = [s for s, _ in ranked_sents[:k]]

        # deletion: remove top-k from full text
        removed_text = remove_sentences(full_text, top_k)
        p_removed    = get_prob(tok, model, removed_text, pred_idx)
        del_curve.append(round(p_full - p_removed, 4))

        # insertion: only top-k sentences
        only_text = only_sentences(top_k)
        p_only    = get_prob(tok, model, only_text, pred_idx)
        ins_curve.append(round(abs(p_full - p_only), 4))

    # pad to max_k with last value if article has fewer sentences
    while len(del_curve) < max_k:
        del_curve.append(del_curve[-1] if del_curve else 0.0)
        ins_curve.append(ins_curve[-1] if ins_curve else 0.0)

    aopc_del = round(float(np.mean(del_curve)), 4)
    aopc_ins = round(float(np.mean(ins_curve)), 4)
    return del_curve, ins_curve, aopc_del, aopc_ins


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    inv_path  = ROOT / "Reports" / "XAI_Full_Investigation.csv"
    text_path = ROOT / "Reports" / "Detailed_Test_Predictions.csv"
    out_csv   = ROOT / "Reports" / "XAI_AOPC.csv"
    out_md    = ROOT / "Reports" / "XAI_AOPC_Report.md"

    inv_df  = pd.read_csv(inv_path)
    text_df = pd.read_csv(text_path)
    text_lookup = dict(zip(text_df.index, text_df["text"]))

    tok, model = load_model()
    n   = len(inv_df)
    MAX_K = 5
    records = []

    for i, row in inv_df.iterrows():
        idx        = row["idx"]
        full_text  = str(text_lookup.get(idx, ""))
        prediction = row["prediction"]
        pred_idx   = 0 if prediction == "BUY" else 1
        conf       = float(row["confidence"])
        p_full     = conf  # predicted-class probability

        ids, amask = encode(tok, full_text)
        rec = {
            "idx": idx, "date": row["date"], "company": row["company"],
            "prediction": prediction, "true_label": row["true_label"],
            "correct": row["correct"], "confidence": conf, "p_full": p_full,
        }

        for m in METHODS:
            ranked = XAI_FNS[m](tok, model, full_text, ids, amask, pred_idx)

            if not ranked:
                for k in range(1, MAX_K+1):
                    rec[f"{m}_del_k{k}"] = 0.0
                    rec[f"{m}_ins_k{k}"] = 0.0
                rec[f"{m}_aopc_del"] = 0.0
                rec[f"{m}_aopc_ins"] = 0.0
                continue

            del_curve, ins_curve, aopc_del, aopc_ins = compute_aopc(
                tok, model, full_text, ranked, pred_idx, p_full, MAX_K
            )

            for k in range(MAX_K):
                rec[f"{m}_del_k{k+1}"] = del_curve[k]
                rec[f"{m}_ins_k{k+1}"] = ins_curve[k]
            rec[f"{m}_aopc_del"] = aopc_del
            rec[f"{m}_aopc_ins"] = aopc_ins

        records.append(rec)
        if (i+1) % 10 == 1:
            print(f"  [{i+1}/{n}] {row['company']}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(out_df)} rows -> {out_csv}")

    # ── report ────────────────────────────────────────────────────────────────
    lines = [
        "# XAI AOPC Evaluation — Area Over the Perturbation Curve",
        "",
        f"**Rows:** {len(out_df)}  |  **Max rank tested:** {MAX_K}",
        "",
        "Based on the ERASER benchmark (DeYoung et al., ACL 2020).",
        "",
        "| Metric | Formula | Ideal |",
        "|--------|---------|-------|",
        "| AOPC Deletion | avg(P_full - P_removed_k) for k=1..5 | **High** (sentences were necessary) |",
        "| AOPC Insertion | avg(|P_full - P_only_k|) for k=1..5 | **Low** (sentences alone sufficient) |",
        "",
        "---",
        "",
        "## 1. AOPC Summary — All Methods",
        "",
        "| Method | AOPC Deletion | AOPC Insertion | Rank (Deletion) | Rank (Insertion) |",
        "|--------|:-------------:|:--------------:|:---------------:|:----------------:|",
    ]

    del_avgs = {m: out_df[f"{m}_aopc_del"].mean() for m in METHODS}
    ins_avgs = {m: out_df[f"{m}_aopc_ins"].mean() for m in METHODS}
    del_rank = sorted(METHODS, key=lambda m: del_avgs[m], reverse=True)
    ins_rank = sorted(METHODS, key=lambda m: ins_avgs[m])

    for m in METHODS:
        dr = del_rank.index(m) + 1
        ir = ins_rank.index(m) + 1
        lines.append(
            f"| {SHORT[m]} | {del_avgs[m]:+.4f} | {ins_avgs[m]:.4f} | #{dr} | #{ir} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Deletion Curve — Average P_full - P_removed at Each Rank",
        "",
        "How much confidence drops as we remove top-1, top-2, ... top-5 sentences.",
        "Steeper drop = sentences more necessary.",
        "",
        "| Method | k=1 | k=2 | k=3 | k=4 | k=5 | AOPC |",
        "|--------|-----|-----|-----|-----|-----|------|",
    ]
    for m in METHODS:
        vals = [f"{out_df[f'{m}_del_k{k}'].mean():+.4f}" for k in range(1, MAX_K+1)]
        lines.append(f"| {SHORT[m]} | " + " | ".join(vals) + f" | {del_avgs[m]:+.4f} |")

    lines += [
        "",
        "## 3. Insertion Curve — Average |P_full - P_only| at Each Rank",
        "",
        "How much confidence gap closes as we add top-1, top-2, ... top-5 sentences.",
        "Faster closing = sentences more sufficient.",
        "",
        "| Method | k=1 | k=2 | k=3 | k=4 | k=5 | AOPC |",
        "|--------|-----|-----|-----|-----|-----|------|",
    ]
    for m in METHODS:
        vals = [f"{out_df[f'{m}_ins_k{k}'].mean():.4f}" for k in range(1, MAX_K+1)]
        lines.append(f"| {SHORT[m]} | " + " | ".join(vals) + f" | {ins_avgs[m]:.4f} |")

    lines += [
        "",
        "---",
        "",
        "## 4. AOPC by Model Correctness",
        "",
        "| Method | AOPC Del (Correct) | AOPC Del (Wrong) | AOPC Ins (Correct) | AOPC Ins (Wrong) |",
        "|--------|-------------------|-----------------|-------------------|-----------------|",
    ]
    correct = out_df[out_df["correct"]==1]
    wrong   = out_df[out_df["correct"]==0]
    for m in METHODS:
        lines.append(
            f"| {SHORT[m]} | "
            f"{correct[f'{m}_aopc_del'].mean():+.4f} | "
            f"{wrong[f'{m}_aopc_del'].mean():+.4f} | "
            f"{correct[f'{m}_aopc_ins'].mean():.4f} | "
            f"{wrong[f'{m}_aopc_ins'].mean():.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Final Ranking",
        "",
        "Composite = 0.5 × norm(AOPC_del) + 0.5 × norm(1/AOPC_ins)",
        "",
        "| Rank | Method | AOPC Del | AOPC Ins | Composite |",
        "|------|--------|----------|----------|-----------|",
    ]
    def norm01(d, higher_better=True):
        vals = list(d.values())
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {k: 0.5 for k in d}
        return {k: (v-mn)/(mx-mn) if higher_better else (mx-v)/(mx-mn)
                for k, v in d.items()}

    n_del = norm01(del_avgs, higher_better=True)
    n_ins = norm01(ins_avgs, higher_better=False)
    composite = {m: 0.5*n_del[m] + 0.5*n_ins[m] for m in METHODS}
    ranked = sorted(METHODS, key=lambda m: composite[m], reverse=True)
    for rank, m in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | **{SHORT[m]}** | "
            f"{del_avgs[m]:+.4f} | {ins_avgs[m]:.4f} | {composite[m]:.4f} |"
        )

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved -> {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
