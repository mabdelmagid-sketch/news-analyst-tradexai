"""
Full Test-Set XAI Evaluation
=============================
1. Loads the fine-tuned FinBERT sentiment model
2. Runs XAI (last-layer attention) on all 681 test rows
3. Extracts top-3 sentences per article
4. Scores explainability per row using keyword-based plausibility
5. Saves Reports/XAI_Full_TestSet_Evaluation.csv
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

ROOT   = Path(__file__).parent
WEIGHTS = ROOT / "finetuned_sentiment_model.pth"
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── financial keywords for explainability scoring ──────────────────────────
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
    "inflation", "uncertain", "drawdown", "underweight", "cautious",
]


# ── model ──────────────────────────────────────────────────────────────────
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

    def forward(self, input_ids, attention_mask):
        out = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_attentions=True, return_dict=True,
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
    print(f"  OK  (device={DEVICE})")
    return tok, model


# ── helpers ────────────────────────────────────────────────────────────────
def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def run_xai(tok, model, text):
    enc = tok(text, max_length=512, truncation=True,
               padding="max_length", return_tensors="pt")
    ids  = enc["input_ids"].to(DEVICE)
    mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits, attentions = model(ids, mask)

    probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    label    = "BUY" if pred_idx == 1 else "DON'T BUY"
    conf     = float(probs[pred_idx])

    # XAI: last-layer attention, CLS row
    last_layer = attentions[-1].squeeze(0).mean(dim=0)
    cls_row    = last_layer[0].cpu().numpy()
    mask_np    = mask.cpu().numpy()[0].astype(bool)
    cls_row    = cls_row * mask_np
    if cls_row.max() > 0:
        cls_row = cls_row / cls_row.max()

    tokens    = tok.convert_ids_to_tokens(enc["input_ids"][0])
    sentences = split_sentences(text)

    sent_scores = []
    for sent in sentences:
        sl = sent.lower()
        score = sum(
            float(cls_row[i])
            for i, t in enumerate(tokens)
            if t not in ("[CLS]", "[SEP]", "[PAD]")
            and t.replace("##", "").lower()
            and t.replace("##", "").lower() in sl
        )
        sent_scores.append(score)

    ranked = sorted(zip(sentences, sent_scores), key=lambda x: x[1], reverse=True)
    top3   = ranked[:3]
    return label, conf, probs, top3


def keyword_plausibility(sentence, prediction):
    """Score 0-1: how well does the sentence's tone match the prediction."""
    sl = sentence.lower()
    pos = sum(1 for k in POSITIVE_KW if k in sl)
    neg = sum(1 for k in NEGATIVE_KW if k in sl)
    total = pos + neg
    if total == 0:
        return 0.5  # neutral / no signal
    pos_ratio = pos / total
    # BUY should have high pos_ratio; DON'T BUY should have low pos_ratio
    if prediction == "BUY":
        return round(pos_ratio, 4)
    else:
        return round(1 - pos_ratio, 4)


def explainability_score(top3_sentences, prediction, confidence):
    """
    Composite explainability score (0-1):
      - avg keyword plausibility of top-3 sentences   (weight 0.5)
      - model confidence                               (weight 0.3)
      - coverage: fraction of top-3 that have ≥1 keyword (weight 0.2)
    """
    kp_scores = [keyword_plausibility(s, prediction) for s, _ in top3_sentences]
    avg_kp    = np.mean(kp_scores) if kp_scores else 0.5
    coverage  = sum(1 for s, _ in top3_sentences
                    if any(k in s.lower() for k in POSITIVE_KW + NEGATIVE_KW)) / max(len(top3_sentences), 1)
    score = 0.5 * avg_kp + 0.3 * confidence + 0.2 * coverage
    return round(score, 4)


# ── main ──────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(ROOT / "Reports" / "Detailed_Test_Predictions.csv")
    print(f"Test set: {len(df)} rows")

    tok, model = load_model()

    records = []
    for i, row in df.iterrows():
        if i % 50 == 0:
            print(f"  [{i}/{len(df)}] processing ...")

        text = str(row["text"]).strip()
        if not text:
            continue

        try:
            xai_label, conf, probs, top3 = run_xai(tok, model, text)
        except Exception as e:
            print(f"  WARN row {i}: {e}")
            continue

        expl_score = explainability_score(top3, xai_label, conf)
        kp_scores  = [keyword_plausibility(s, xai_label) for s, _ in top3]

        rec = {
            "idx":               i,
            "date":              row.get("date", ""),
            "company":           row.get("company", ""),
            "true_label":        row.get("label", ""),
            "finetuned_pred":    row.get("finetuned_prediction", ""),
            "xai_pred":          xai_label,
            "confidence":        round(conf, 4),
            "prob_buy":          round(float(probs[1]), 4),
            "prob_dont_buy":     round(float(probs[0]), 4),
            # top sentences
            "sent1":             top3[0][0] if len(top3) > 0 else "",
            "sent1_attn":        round(top3[0][1], 4) if len(top3) > 0 else 0,
            "sent1_kp":          kp_scores[0] if len(kp_scores) > 0 else 0,
            "sent2":             top3[1][0] if len(top3) > 1 else "",
            "sent2_attn":        round(top3[1][1], 4) if len(top3) > 1 else 0,
            "sent2_kp":          kp_scores[1] if len(kp_scores) > 1 else 0,
            "sent3":             top3[2][0] if len(top3) > 2 else "",
            "sent3_attn":        round(top3[2][1], 4) if len(top3) > 2 else 0,
            "sent3_kp":          kp_scores[2] if len(kp_scores) > 2 else 0,
            # explainability
            "explainability_score": expl_score,
            "avg_keyword_plausibility": round(np.mean(kp_scores), 4) if kp_scores else 0,
            "keyword_coverage":  round(sum(1 for s in kp_scores if s != 0.5) / max(len(kp_scores), 1), 4),
        }
        records.append(rec)

    out_df = pd.DataFrame(records)
    out_path = ROOT / "Reports" / "XAI_Full_TestSet_Evaluation.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nDone. Saved {len(out_df)} rows -> {out_path}")

    # summary
    print("\n=== Explainability Summary ===")
    print(f"  Avg explainability score : {out_df['explainability_score'].mean():.4f}")
    print(f"  Avg keyword plausibility : {out_df['avg_keyword_plausibility'].mean():.4f}")
    print(f"  Avg keyword coverage     : {out_df['keyword_coverage'].mean():.4f}")
    print(f"  Avg model confidence     : {out_df['confidence'].mean():.4f}")
    print(f"  High-quality rows (>=0.7): {(out_df['explainability_score'] >= 0.7).sum()} / {len(out_df)}")
    print(f"  Low-quality rows  (<0.5) : {(out_df['explainability_score'] < 0.5).sum()} / {len(out_df)}")


if __name__ == "__main__":
    main()
