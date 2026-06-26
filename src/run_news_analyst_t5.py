"""
News Analyst Module – T5-small fallback
========================================
Identical to run_news_analyst_demo.py except Step 3 uses T5-small
(fully cached, no download needed) instead of RWKV Raven 1.5B.
"""

import os
import re
import sys
import warnings
import textwrap
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    BertModel,
    BertTokenizerFast,
    RwkvForCausalLM,
    logging as hf_logging,
)

hf_logging.set_verbosity_error()

ROOT = Path(__file__).parent
SENTIMENT_WEIGHTS = ROOT / "finetuned_sentiment_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAMPLE = {
    "company": "CIB (Commercial International Bank)",
    "date": "2024-11-14",
    "headline": "CIB Reports Record Q3 Earnings, Raises Full-Year Guidance",
    "article": (
        "Commercial International Bank (CIB) reported record third-quarter net profit "
        "of EGP 12.4 billion, surpassing analyst consensus estimates by approximately 18%, "
        "driven by strong net interest income and expanding loan book across corporate and "
        "retail segments. "
        "Management raised its full-year return-on-equity guidance to above 30%, citing "
        "robust deposit growth and improved asset quality ratios. "
        "Non-performing loans declined to 3.1% of total loans, well below the sector average "
        "of 4.8%, reflecting disciplined underwriting standards maintained throughout the year. "
        "However, management cautioned that rising inflation and potential currency volatility "
        "could pressure net interest margins in the coming quarters. "
        "Capital adequacy ratio stood at 22.3%, providing a comfortable buffer above regulatory "
        "requirements, and the bank declared an interim dividend of EGP 3.50 per share. "
        "Analysts from EFG Hermes and CI Capital revised their price targets upward by an "
        "average of 15%, maintaining overweight and buy ratings on the stock."
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════
class FineTunedSentimentModel(nn.Module):
    def __init__(self, base_model: BertModel):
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
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True,
        )
        pooled = out.last_hidden_state[:, 0, :]
        logits = self.classifier(pooled)
        return logits, out.attentions


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – SENTIMENT
# ══════════════════════════════════════════════════════════════════════════════
def load_sentiment_model():
    print("  Loading FinBERT tokenizer & base model ...")
    tokenizer = BertTokenizerFast.from_pretrained("ProsusAI/finbert")
    base      = BertModel.from_pretrained("ProsusAI/finbert")
    model     = FineTunedSentimentModel(base)
    state     = torch.load(SENTIMENT_WEIGHTS, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    print(f"  OK Sentiment model loaded from {SENTIMENT_WEIGHTS.name}")
    return tokenizer, model


def run_sentiment(tokenizer, model, text: str):
    enc = tokenizer(text, max_length=256, truncation=True,
                    padding="max_length", return_tensors="pt")
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    with torch.no_grad():
        logits, attentions = model(input_ids, attention_mask)
    probs    = F.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    label    = "BUY" if pred_idx == 1 else "DON'T BUY"
    tokens   = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    return label, float(probs[pred_idx]), probs, tokens, attentions, enc["attention_mask"][0]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – XAI
# ══════════════════════════════════════════════════════════════════════════════
def split_sentences(text: str):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def xai_top_sentences(tokens, attentions, attention_mask, text: str, top_k: int = 3):
    last_layer = attentions[-1]
    avg_heads  = last_layer.squeeze(0).mean(dim=0)
    cls_row    = avg_heads[0].cpu().numpy()
    mask       = attention_mask.cpu().numpy().astype(bool)
    cls_row    = cls_row * mask
    if cls_row.max() > 0:
        cls_row = cls_row / cls_row.max()
    sentences  = split_sentences(text)
    if not sentences:
        return [], []
    sent_scores = []
    for sent in sentences:
        sent_lower = sent.lower()
        score = sum(
            float(cls_row[i])
            for i, tok in enumerate(tokens)
            if tok not in ("[CLS]", "[SEP]", "[PAD]")
            and tok.replace("##", "").lower()
            and tok.replace("##", "").lower() in sent_lower
        )
        sent_scores.append(score)
    ranked = sorted(zip(sentences, sent_scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k], ranked[top_k:]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – fin-rwkv-169M generative (finance-tuned causal LM, fully cached)
# ══════════════════════════════════════════════════════════════════════════════
FIN_RWKV_ID = "umuthopeyildirim/fin-rwkv-169M"


def load_fin_rwkv():
    print(f"  Loading {FIN_RWKV_ID} (finance-tuned causal LM, cached) ...")
    tokenizer = AutoTokenizer.from_pretrained(FIN_RWKV_ID)
    model     = RwkvForCausalLM.from_pretrained(FIN_RWKV_ID)
    model.to(DEVICE).eval()
    print("  OK fin-rwkv-169M ready")
    return tokenizer, model


def build_fin_rwkv_prompt(sample, sentiment_label, top_sentences):
    lines = []
    for i, (sent, score) in enumerate(top_sentences, 1):
        sentiment_word = "positive" if sentiment_label == "BUY" else "negative"
        lines.append(
            f'News [{i}]: "{sent}" '
            f"This indicates {sentiment_word} sentiment because"
        )
    return "\n\n".join(lines)


def run_fin_rwkv(tokenizer, model, prompts: list, max_new_tokens: int = 60):
    results = []
    for prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,          # greedy for factual completion
                repetition_penalty=1.3,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = out[0][input_len:]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        # stop at sentence boundary or newline
        for stop in [".", "\n", "News ["]:
            if stop in text:
                text = text[:text.index(stop) + (1 if stop == "." else 0)]
                break
        results.append(text.strip())
    return results


# ══════════════════════════════════════════════════════════════════════════════
# REPORT RENDERER
# ══════════════════════════════════════════════════════════════════════════════
DIVIDER   = "=" * 72
THIN_LINE = "-" * 72


def render_report(sample, sentiment_label, sentiment_conf, probs,
                  top_sentences, explanations, model_tag="fin-rwkv-169M"):
    lines = [
        "",
        DIVIDER,
        "  TradeXAI  News Analyst Report",
        DIVIDER,
        f"  Company  : {sample['company']}",
        f"  Date     : {sample['date']}",
        f"  Headline : {sample['headline']}",
        THIN_LINE,
        "",
        "  STEP 1 -- FinBERT Sentiment (fine-tuned, return-aware)",
        "",
        f"    Signal     : {sentiment_label}",
        f"    Confidence : {sentiment_conf:.1%}",
        f"    P(BUY)     : {probs[1]:.4f}   P(DON'T BUY) : {probs[0]:.4f}",
        "",
        "  STEP 2 + 3 -- XAI Sentences + fin-rwkv-169M Sentiment Explanation",
        "",
        "  Top attended sentences with model-generated sentiment reasoning:",
        "",
    ]
    for rank, ((sent, score), explanation) in enumerate(zip(top_sentences, explanations), 1):
        wrapped_sent = textwrap.fill(sent, width=64,
                                     initial_indent="      ",
                                     subsequent_indent="      ")
        wrapped_exp = textwrap.fill(
            f"...because {explanation}" if explanation else "(no explanation)",
            width=64, initial_indent="      -> ", subsequent_indent="         "
        )
        lines += [
            f"    [{rank}] Attention score: {score:.4f}",
            wrapped_sent,
            wrapped_exp,
            "",
        ]
    lines += [DIVIDER, ""]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    text = f"{SAMPLE['headline']}. {SAMPLE['article']}"

    print("\n[1/3] Running FinBERT sentiment model ...")
    sent_tok, sent_model = load_sentiment_model()
    s_label, s_conf, s_probs, tokens, attentions, attn_mask = run_sentiment(
        sent_tok, sent_model, text
    )
    print(f"      -> {s_label}  (confidence {s_conf:.1%})")

    print("\n[2/3] Running XAI sentence filtering ...")
    top_sents, _ = xai_top_sentences(tokens, attentions, attn_mask, text, top_k=3)
    for i, (s, sc) in enumerate(top_sents, 1):
        short = s[:70] + ("..." if len(s) > 70 else "")
        print(f'      [{i}] score={sc:.4f}  "{short}"')

    print("\n[3/3] Running fin-rwkv-169M sentiment explanation per sentence ...")
    rwkv_tok, rwkv_model = load_fin_rwkv()
    prompts      = [build_fin_rwkv_prompt(SAMPLE, s_label, [sent])[0:] for sent in [
                       (s, sc) for s, sc in top_sents
                   ]]
    # build one prompt per sentence
    prompts = [
        f'News: "{sent}" This indicates {"positive" if s_label == "BUY" else "negative"} sentiment because'
        for sent, _ in top_sents
    ]
    explanations = run_fin_rwkv(rwkv_tok, rwkv_model, prompts)
    for i, (exp, (sent, _)) in enumerate(zip(explanations, top_sents), 1):
        print(f"      [{i}] ...because {exp}")

    report = render_report(SAMPLE, s_label, s_conf, s_probs, top_sents, explanations)
    print(report)

    out = ROOT / "Reports" / "Sample_Analyst_Report_T5.txt"
    out.write_text(report, encoding="utf-8")
    print(f"Report saved -> {out}")


if __name__ == "__main__":
    main()
