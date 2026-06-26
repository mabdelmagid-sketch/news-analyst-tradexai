"""
News Analyst Module – End-to-End Demo
======================================
Step 1: FinBERT sentiment prediction (finetuned, return-aware)
Step 2: XAI – last-layer attention → sentence ranking → top-3 filter
Step 3: RWKV fin-rwkv-169M (causal LM) → writes clean analyst report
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

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
SENTIMENT_WEIGHTS  = ROOT / "finetuned_sentiment_model.pth"
RWKV_HEAD_WEIGHTS  = ROOT / "Reports" / "RWKV_Finetuned_Classifier" / "classifier_head.pth"
RWKV_TOKENIZER_DIR = ROOT / "Reports" / "RWKV_Finetuned_Classifier" / "tokenizer"
RWKV_FINANCE_ID    = "umuthopeyildirim/fin-rwkv-169M"   # used as classifier
RWKV_CHAT_ID       = "RWKV/rwkv-raven-1b5"             # instruction-tuned, used for report writing
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ══════════════════════════════════════════════════════════════════════════════
# SAMPLE INPUT  (real-style Egyptian-market article)
# ══════════════════════════════════════════════════════════════════════════════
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
        return logits, out.attentions          # attentions: tuple of 12 tensors




# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – LOAD SENTIMENT MODEL
# ══════════════════════════════════════════════════════════════════════════════
def load_sentiment_model():
    print("  Loading FinBERT tokenizer & base model …")
    tokenizer  = BertTokenizerFast.from_pretrained("ProsusAI/finbert")
    base       = BertModel.from_pretrained("ProsusAI/finbert")
    model      = FineTunedSentimentModel(base)
    state      = torch.load(SENTIMENT_WEIGHTS, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    print(f"  ✓ Sentiment model loaded from {SENTIMENT_WEIGHTS.name}")
    return tokenizer, model


def run_sentiment(tokenizer, model, text: str):
    enc = tokenizer(
        text, max_length=256, truncation=True,
        padding="max_length", return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits, attentions = model(input_ids, attention_mask)

    probs     = F.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_idx  = int(np.argmax(probs))
    label     = "BUY" if pred_idx == 1 else "DON'T BUY"
    confidence= float(probs[pred_idx])

    # return tokens for XAI
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    return label, confidence, probs, tokens, attentions, enc["attention_mask"][0]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – XAI: attention-based sentence ranking
# ══════════════════════════════════════════════════════════════════════════════
def split_sentences(text: str):
    # simple sentence splitter (no nltk dependency required)
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]


def xai_top_sentences(tokens, attentions, attention_mask, text: str, top_k: int = 3):
    """
    Last-layer attention XAI:
      1. Take last transformer layer attention [1, 12, seq, seq]
      2. Mean across 12 heads → [seq, seq]
      3. Use CLS row → importance score per token
      4. Map tokens back to character positions → score each sentence
    """
    last_layer = attentions[-1]                         # [1, 12, seq, seq]
    avg_heads  = last_layer.squeeze(0).mean(dim=0)      # [seq, seq]
    cls_row    = avg_heads[0].cpu().numpy()             # [seq]

    # mask padding
    mask = attention_mask.cpu().numpy().astype(bool)
    cls_row = cls_row * mask
    if cls_row.max() > 0:
        cls_row = cls_row / cls_row.max()

    sentences = split_sentences(text)
    if not sentences:
        return [], []

    # score each sentence by summing token scores that overlap with it
    sent_scores = []
    text_lower  = text.lower()
    for sent in sentences:
        sent_lower = sent.lower()
        score = 0.0
        for i, tok in enumerate(tokens):
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            tok_clean = tok.replace("##", "").lower()
            if tok_clean and tok_clean in sent_lower:
                score += float(cls_row[i])
        sent_scores.append(score)

    ranked = sorted(
        zip(sentences, sent_scores), key=lambda x: x[1], reverse=True
    )
    top     = ranked[:top_k]
    others  = ranked[top_k:]
    return top, others


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – RWKV AS GENERATIVE MODEL (writes clean analyst report)
# ══════════════════════════════════════════════════════════════════════════════
def load_rwkv_generative():
    print(f"  Loading {RWKV_CHAT_ID} (instruction-tuned causal LM) …")
    tokenizer = AutoTokenizer.from_pretrained(RWKV_CHAT_ID, trust_remote_code=True)
    # Load on CPU — avoids GPU OOM from fragmentation; RWKV inference is fast enough on CPU
    model     = RwkvForCausalLM.from_pretrained(
        RWKV_CHAT_ID, trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    model.to("cpu").eval()
    print("  ✓ RWKV Raven generative model ready")
    return tokenizer, model


def build_prompt(sample, sentiment_label, sentiment_conf, top_sentences):
    # Simple sentence-completion prompt — works better than structured tasks on small LMs
    ev = " ".join(s for s, _ in top_sentences)
    signal_word = "cautious" if sentiment_label == "DON'T BUY" else "positive"
    return (
        f"{sample['company']} ({sample['date']}): {sample['headline']}. "
        f"Key evidence: {ev} "
        f"Overall, the outlook for {sample['company']} is {signal_word} because"
    )


def run_rwkv_generative(tokenizer, model, prompt: str, max_new_tokens: int = 80):
    enc = tokenizer(prompt, return_tensors="pt").to("cpu")
    input_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,             # greedy — more factual, less drift
            repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = out[0][input_len:]
    raw = tokenizer.decode(generated, skip_special_tokens=True).strip()

    # Stop at drift markers — find earliest occurrence
    drift_markers = ["\n\n", "\nBob:", "\nAlice:", "\nAI:", " AI:", "###",
                     "Below is an instruction", "User:", "Passage:"]
    earliest = len(raw)
    for marker in drift_markers:
        idx = raw.find(marker)
        if idx != -1 and idx < earliest:
            earliest = idx
    raw = raw[:earliest].strip()

    # Trim to last complete sentence
    last_period = raw.rfind(".")
    if last_period > 20:
        raw = raw[:last_period + 1]

    return raw.strip()


# ══════════════════════════════════════════════════════════════════════════════
# REPORT RENDERER
# ══════════════════════════════════════════════════════════════════════════════
DIVIDER   = "=" * 72
THIN_LINE = "-" * 72

def render_report(sample, sentiment_label, sentiment_conf, probs,
                  top_sentences, rwkv_analyst_note):
    lines = []

    lines += [
        "",
        DIVIDER,
        "  TradeXAI  News Analyst Report",
        DIVIDER,
        f"  Company  : {sample['company']}",
        f"  Date     : {sample['date']}",
        f"  Headline : {sample['headline']}",
        THIN_LINE,
    ]

    # step 1
    signal_str = "BUY" if sentiment_label == "BUY" else "DON'T BUY"
    lines += [
        "",
        "  STEP 1 -- FinBERT Sentiment (fine-tuned, return-aware)",
        "",
        f"    Signal     : {signal_str}",
        f"    Confidence : {sentiment_conf:.1%}",
        f"    P(BUY)     : {probs[1]:.4f}   P(DON'T BUY) : {probs[0]:.4f}",
        "",
    ]

    # step 2
    lines += [
        "  STEP 2 -- XAI Sentence Filtering (last-layer attention)",
        "",
        "  Sentences ranked by how much the model attended to them:",
        "",
    ]
    for rank, (sent, score) in enumerate(top_sentences, start=1):
        wrapped = textwrap.fill(sent, width=64,
                                initial_indent="      ",
                                subsequent_indent="      ")
        lines += [f"    [{rank}] Attention score: {score:.4f}", wrapped, ""]

    # step 3
    lines += [
        "  STEP 3 -- RWKV Raven 1.5B (instruction-tuned) -- Analyst Note",
        "",
        "  The top evidence sentences were fed to the RWKV language model",
        "  to produce the following clean analyst note:",
        "",
    ]
    for line in textwrap.wrap(rwkv_analyst_note, width=68):
        lines.append(f"    {line}")
    lines += ["", DIVIDER, ""]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    text = f"{SAMPLE['headline']}. {SAMPLE['article']}"

    # ── Step 1: sentiment ───────────────────────────────────────────────────
    print("\n[1/3] Running FinBERT sentiment model …")
    sent_tok, sent_model = load_sentiment_model()
    s_label, s_conf, s_probs, tokens, attentions, attn_mask = run_sentiment(
        sent_tok, sent_model, text
    )
    print(f"      → {s_label}  (confidence {s_conf:.1%})")

    # free VRAM before loading RWKV Raven
    del sent_model
    torch.cuda.empty_cache()

    # ── Step 2: XAI ─────────────────────────────────────────────────────────
    print("\n[2/3] Running XAI sentence filtering …")
    top_sents, _ = xai_top_sentences(tokens, attentions, attn_mask, text, top_k=3)
    for i, (s, sc) in enumerate(top_sents, 1):
        short = s[:70] + ("…" if len(s) > 70 else "")
        print(f'      [{i}] score={sc:.4f}  "{short}"')

    # ── Step 3: RWKV generative ──────────────────────────────────────────────
    print("\n[3/3] Running RWKV fin-rwkv-169M to write analyst note …")
    rwkv_tok, rwkv_model = load_rwkv_generative()
    prompt = build_prompt(SAMPLE, s_label, s_conf, top_sents)
    # The prompt already contains the opening of the analyst sentence;
    # the model generates the continuation. We join them for the final note.
    analyst_note = run_rwkv_generative(rwkv_tok, rwkv_model, prompt)
    print(f"      → Generated {len(analyst_note.split())} words")

    # ── Render report ────────────────────────────────────────────────────────
    report = render_report(
        SAMPLE, s_label, s_conf, s_probs,
        top_sents, analyst_note,
    )
    print(report)

    # save
    out = ROOT / "Reports" / "Sample_Analyst_Report.txt"
    out.write_text(report, encoding="utf-8")
    print(f"Report saved → {out}")


if __name__ == "__main__":
    main()
