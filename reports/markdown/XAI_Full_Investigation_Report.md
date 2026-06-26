# XAI Full Investigation Report — 2025 Test Rows

**Rows:** 93  |  **Model:** FinBERT fine-tuned (return-aware)  |  **Date:** 2026-05-08

---

## 1. Verdict Distribution

| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |
|---------|-----------|-----------|-------------|---------|---------|
| STRONG | 5 (5%) | 7 (8%) | 5 (5%) | 6 (6%) | 6 (6%) |
| ADEQUATE | 22 (24%) | 22 (24%) | 22 (24%) | 17 (18%) | 20 (22%) |
| WEAK | 13 (14%) | 11 (12%) | 12 (13%) | 22 (24%) | 15 (16%) |
| MISLEADING | 53 (57%) | 53 (57%) | 54 (58%) | 48 (52%) | 52 (56%) |

## 2. XAI Quality Metrics (avg across 93 rows)

| Metric | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |
|--------|-----------|-----------|-------------|---------|---------|
| Alignment score | 0.3712 | 0.3742 | 0.3688 | 0.3710 | 0.3652 |
| Directional consistency | 0.5735 | 0.5806 | 0.5699 | 0.5448 | 0.5699 |
| Informativeness | 0.6035 | 0.6213 | 0.6182 | 0.5607 | 0.6194 |
| Figure density | 3.6918 | 3.8996 | 3.8925 | 3.3262 | 3.8244 |
| Keyword richness | 1.4337 | 1.4588 | 1.4695 | 1.1362 | 1.4301 |
| % Misleading | 57.0% | 57.0% | 58.1% | 51.6% | 55.9% |

## 3. Informativeness vs. Alignment

> **Key question:** Do more informative sentences also align better with the signal?

- **Attn**: Pearson r = -0.5551 (informativeness vs alignment)
- **G×I**: Pearson r = -0.4954 (informativeness vs alignment)
- **IG**: Pearson r = -0.5036 (informativeness vs alignment)
- **CAM**: Pearson r = -0.4936 (informativeness vs alignment)
- **Roll**: Pearson r = -0.4996 (informativeness vs alignment)

> A low or negative correlation means: informative sentences are NOT the ones that
> match the signal direction — the XAI is highlighting rich content that contradicts the prediction.

## 4. Ground Truth Analysis

- Correct predictions: **48** / 93 (51.6%)
- Incorrect predictions: **45** / 93 (48.4%)

### XAI Quality When Prediction is CORRECT vs INCORRECT

| Metric | Correct Predictions | Incorrect Predictions | Difference |
|--------|--------------------|-----------------------|------------|
| Attn alignment | 0.3336 | 0.4113 | -0.0777 |
| G×I alignment | 0.3521 | 0.3977 | -0.0456 |
| IG alignment | 0.3463 | 0.3928 | -0.0465 |
| CAM alignment | 0.3218 | 0.4235 | -0.1017 |
| Roll alignment | 0.3382 | 0.3940 | -0.0558 |

### Full Cross-Tab: All Verdict Categories vs Model Correctness

| Method | Verdict | Correct | Wrong | Total | % Correct |
|--------|---------|---------|-------|-------|-----------|
| Attn | STRONG | 3 | 2 | 5 | 60.0% |
| Attn | ADEQUATE | 9 | 13 | 22 | 40.9% |
| Attn | WEAK | 5 | 8 | 13 | 38.5% |
| Attn | MISLEADING | 31 | 22 | 53 | 58.5% |
| | | | | | |
| G×I | STRONG | 4 | 3 | 7 | 57.1% |
| G×I | ADEQUATE | 10 | 12 | 22 | 45.5% |
| G×I | WEAK | 3 | 8 | 11 | 27.3% |
| G×I | MISLEADING | 31 | 22 | 53 | 58.5% |
| | | | | | |
| IG | STRONG | 2 | 3 | 5 | 40.0% |
| IG | ADEQUATE | 10 | 12 | 22 | 45.5% |
| IG | WEAK | 5 | 7 | 12 | 41.7% |
| IG | MISLEADING | 31 | 23 | 54 | 57.4% |
| | | | | | |
| CAM | STRONG | 2 | 4 | 6 | 33.3% |
| CAM | ADEQUATE | 7 | 10 | 17 | 41.2% |
| CAM | WEAK | 9 | 13 | 22 | 40.9% |
| CAM | MISLEADING | 30 | 18 | 48 | 62.5% |
| | | | | | |
| Roll | STRONG | 3 | 3 | 6 | 50.0% |
| Roll | ADEQUATE | 9 | 11 | 20 | 45.0% |
| Roll | WEAK | 5 | 10 | 15 | 33.3% |
| Roll | MISLEADING | 31 | 21 | 52 | 59.6% |

> **Key insight — MISLEADING has the HIGHEST % correct:** ~57–63% of MISLEADING cases the
> model was actually right. The XAI looks bad but the model learned a counterintuitive
> "sell the news" pattern — positive articles predicting negative post-publication returns.
>
> **WEAK has the LOWEST % correct:** ~27–41%. When XAI picks weak/uninformative sentences,
> those tend to be genuinely wrong predictions — the model had no reliable signal at all.
>
> **STRONG does NOT guarantee correctness:** only 33–60% correct, barely above the 51.6%
> overall baseline — a strong-looking explanation does not mean the model was right.

## 5. Sentence Overlap Between Methods (avg Jaccard)

| Pair | Avg Jaccard | Interpretation |
|------|-------------|----------------|
| Attention vs Grad×Input | 0.6269 | Very similar selections |
| Attention vs Integ Grads | 0.6376 | Very similar selections |
| Attention vs GradCAM | 0.3989 | Moderate overlap |
| Attention vs Rollout | 0.5989 | Moderate overlap |
| GradCAM vs Integ Grads | 0.3785 | Moderate overlap |
| GradCAM vs Rollout | 0.4280 | Moderate overlap |

## 6. MISLEADING Deep Dive — What Sentences Were Selected?

Showing the most glaring MISLEADING cases per method (where all 3 sentences contradict the signal):

### Attn — Worst Cases

**idx 592 - 02. AMOC - DON'T BUY (true: DONT_BUY, model correct)**
- AMOC's consolidated profits exceed EGP 641.5m H1-24/25 Cairo – Mubasher: Alexandria Mineral Oils Company (AMOC) posted n
- As for the standalone business, non-consolidated net profits after tax increased by 3.90% YoY to EGP 812.42 million in H
- The EGX-listed form recorded sales amounting to EGP 18.24 billion at the end of December 2024, higher by 27.80% year-on-

**idx 595 - 31. Credit Agricole - DON'T BUY (true: DONT_BUY, model correct)**
- Standalone Results 
   Crédit Agricole Egypt logged non-consolidated net profit after tax standing at EGP 8 billion in 2
- Customers’ deposits hit EGP 95.48 billion last year, up 13.44% from EGP 84.17 billion in 2023.
- Standalone net interest income climbed by 55.59% to EGP 17.87 billion in 2024 from EGP 11.90 billion a year earlier, whi

**idx 597 - 25. Abu Dhabi Islamic Bank - DON'T BUY (true: DONT_BUY, model correct)**
- Basic earnings per share (EPS) climbed to EGP 14.02 last year from EGP 8.67 in 2023, while the net income hiked to EGP 1
- Capital Hike  
   The board members agreed to raise the issued and paid-up capital from EGP 6 billion to EGP 12 billion 
- Standalone Financials  
   The standalone net profits climbed to EGP 8.82 billion at the end of December 2024 from EGP 4

### G×I — Worst Cases

**idx 592 - 02. AMOC - DON'T BUY (true: DONT_BUY, model correct)**
- AMOC's consolidated profits exceed EGP 641.5m H1-24/25 Cairo – Mubasher: Alexandria Mineral Oils Company (AMOC) posted n
- As for the standalone business, non-consolidated net profits after tax increased by 3.90% YoY to EGP 812.42 million in H
- The EGX-listed form recorded sales amounting to EGP 18.24 billion at the end of December 2024, higher by 27.80% year-on-

**idx 593 - 05. Beltone Holding - DON'T BUY (true: BUY, model WRONG)**
- Group CEO of Beltone, Dalia Khorshid, commented: “Beltone’s record-breaking performance in 2024 reflects our strategic v
- The consolidated revenues surged by 296.82% year-on-year (YoY) to EGP 7.42 billion during the January-December 2024 peri
- It is worth noting that in the first nine months (9M) of 2024, Beltone achieved a net profit of EGP 1.20 billion, compar

**idx 595 - 31. Credit Agricole - DON'T BUY (true: DONT_BUY, model correct)**
- Crédit Agricole Egypt’s consolidated profits leap 55.5% in 2024; deposits exceed EGP 95.4bn Cairo – Mubasher: Crédit Agr
- Customers’ deposits hit EGP 95.48 billion last year, up 13.44% from EGP 84.17 billion in 2023.
- Standalone Results 
   Crédit Agricole Egypt logged non-consolidated net profit after tax standing at EGP 8 billion in 2

### IG — Worst Cases

**idx 592 - 02. AMOC - DON'T BUY (true: DONT_BUY, model correct)**
- AMOC's consolidated profits exceed EGP 641.5m H1-24/25 Cairo – Mubasher: Alexandria Mineral Oils Company (AMOC) posted n
- As for the standalone business, non-consolidated net profits after tax increased by 3.90% YoY to EGP 812.42 million in H
- The EGX-listed form recorded sales amounting to EGP 18.24 billion at the end of December 2024, higher by 27.80% year-on-

**idx 593 - 05. Beltone Holding - DON'T BUY (true: BUY, model WRONG)**
- Group CEO of Beltone, Dalia Khorshid, commented: “Beltone’s record-breaking performance in 2024 reflects our strategic v
- The consolidated revenues surged by 296.82% year-on-year (YoY) to EGP 7.42 billion during the January-December 2024 peri
- Beltone generates over EGP 1.7bn consolidated net profit in 2024; revenue hits EGP 7.4bn Cairo – Mubasher: Beltone Holdi

**idx 595 - 31. Credit Agricole - DON'T BUY (true: DONT_BUY, model correct)**
- Crédit Agricole Egypt’s consolidated profits leap 55.5% in 2024; deposits exceed EGP 95.4bn Cairo – Mubasher: Crédit Agr
- Standalone Results 
   Crédit Agricole Egypt logged non-consolidated net profit after tax standing at EGP 8 billion in 2
- Customers’ deposits hit EGP 95.48 billion last year, up 13.44% from EGP 84.17 billion in 2023.

### CAM — Worst Cases

**idx 592 - 02. AMOC - DON'T BUY (true: DONT_BUY, model correct)**
- AMOC's consolidated profits exceed EGP 641.5m H1-24/25 Cairo – Mubasher: Alexandria Mineral Oils Company (AMOC) posted n
- The EGX-listed form recorded sales amounting to EGP 18.24 billion at the end of December 2024, higher by 27.80% year-on-
- As for the standalone business, non-consolidated net profits after tax increased by 3.90% YoY to EGP 812.42 million in H

**idx 593 - 05. Beltone Holding - DON'T BUY (true: BUY, model WRONG)**
- Beltone generates over EGP 1.7bn consolidated net profit in 2024; revenue hits EGP 7.4bn Cairo – Mubasher: Beltone Holdi
- The consolidated revenues surged by 296.82% year-on-year (YoY) to EGP 7.42 billion during the January-December 2024 peri
- Earnings per share (EPS) grew to EGP 0.31 in 2024 from EGP 0.14 a year earlier.

**idx 595 - 31. Credit Agricole - DON'T BUY (true: DONT_BUY, model correct)**
- Crédit Agricole Egypt’s consolidated profits leap 55.5% in 2024; deposits exceed EGP 95.4bn Cairo – Mubasher: Crédit Agr
- The EGX-listed lender reported interest income amounting to EGP 17.94 at the end of December 2024, marking a jump of 50.
- Customers’ deposits hit EGP 95.48 billion last year, up 13.44% from EGP 84.17 billion in 2023.

### Roll — Worst Cases

**idx 592 - 02. AMOC - DON'T BUY (true: DONT_BUY, model correct)**
- AMOC's consolidated profits exceed EGP 641.5m H1-24/25 Cairo – Mubasher: Alexandria Mineral Oils Company (AMOC) posted n
- The EGX-listed form recorded sales amounting to EGP 18.24 billion at the end of December 2024, higher by 27.80% year-on-
- As for the standalone business, non-consolidated net profits after tax increased by 3.90% YoY to EGP 812.42 million in H

**idx 593 - 05. Beltone Holding - DON'T BUY (true: BUY, model WRONG)**
- Group CEO of Beltone, Dalia Khorshid, commented: “Beltone’s record-breaking performance in 2024 reflects our strategic v
- The consolidated revenues surged by 296.82% year-on-year (YoY) to EGP 7.42 billion during the January-December 2024 peri
- It is worth noting that in the first nine months (9M) of 2024, Beltone achieved a net profit of EGP 1.20 billion, compar

**idx 595 - 31. Credit Agricole - DON'T BUY (true: DONT_BUY, model correct)**
- Crédit Agricole Egypt’s consolidated profits leap 55.5% in 2024; deposits exceed EGP 95.4bn Cairo – Mubasher: Crédit Agr
- Standalone net interest income climbed by 55.59% to EGP 17.87 billion in 2024 from EGP 11.90 billion a year earlier, whi
- The EGX-listed lender reported interest income amounting to EGP 17.94 at the end of December 2024, marking a jump of 50.

## 7. Best Method Per Row

| Method | Times Best (highest alignment) |
|--------|-------------------------------|
| Attn | 57 |
| CAM | 20 |
| G×I | 11 |
| IG | 3 |
| Roll | 2 |

## 8. Full Per-Row Results

Legend: STR=STRONG, ADQ=ADEQUATE, WEK=WEAK, MIS=MISLEADING

| idx | Date | Company | Signal | True | Correct | Conf | Attn | G×I | IG | CAM | Roll | Best | Attn Info | CAM Info |
|-----|------|---------|--------|------|---------|------|------|-----|----|-----|------|------|-----------|----------|
| 588 | 2025-01-05 | 09. Raya | BUY | DNB | NO | 55% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.34 | 0.26 |
| 589 | 2025-01-06 | 14. Oriental Weave | BUY | DNB | NO | 54% | WEK | WEK | WEK | ADQ | WEK | CAM | 0.32 | 0.45 |
| 590 | 2025-01-13 | 05. Beltone Holdin | BUY | DNB | NO | 51% | ADQ | WEK | ADQ | ADQ | WEK | Attn | 0.33 | 0.41 |
| 591 | 2025-01-16 | 09. Raya | DON'T BUY | BUY | NO | 55% | MIS | MIS | MIS | MIS | WEK | Roll | 0.51 | 0.42 |
| 592 | 2025-01-26 | 02. AMOC | DON'T BUY | DNB | YES | 51% | MIS | MIS | MIS | MIS | MIS | Attn | 0.79 | 0.79 |
| 593 | 2025-02-03 | 05. Beltone Holdin | DON'T BUY | BUY | NO | 55% | MIS | MIS | MIS | MIS | MIS | Attn | 0.85 | 0.80 |
| 594 | 2025-02-05 | 05. Beltone Holdin | BUY | DNB | NO | 56% | STR | STR | STR | STR | STR | Attn | 0.48 | 0.35 |
| 595 | 2025-02-05 | 31. Credit Agricol | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | MIS | MIS | Attn | 0.65 | 0.68 |
| 596 | 2025-02-06 | 18. Abou Kir Ferti | BUY | BUY | YES | 51% | ADQ | STR | ADQ | ADQ | ADQ | CAM | 0.71 | 0.70 |
| 597 | 2025-02-10 | 25. Abu Dhabi Isla | DON'T BUY | DNB | YES | 58% | MIS | MIS | MIS | MIS | MIS | CAM | 0.81 | 0.74 |
| 598 | 2025-02-20 | 05. Beltone Holdin | BUY | DNB | NO | 57% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.31 | 0.35 |
| 599 | 2025-02-24 | 15. TMG Holding | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | MIS | MIS | Attn | 0.83 | 0.81 |
| 600 | 2025-02-24 | 24. Juhayna | BUY | DNB | NO | 51% | ADQ | WEK | WEK | ADQ | ADQ | Attn | 0.23 | 0.35 |
| 601 | 2025-02-27 | 01. Palm Hills | DON'T BUY | BUY | NO | 59% | WEK | WEK | WEK | WEK | WEK | Attn | 0.20 | 0.20 |
| 602 | 2025-02-27 | 19. Telecom Egypt | DON'T BUY | DNB | YES | 60% | MIS | MIS | MIS | MIS | MIS | G×I | 0.82 | 0.87 |
| 603 | 2025-02-27 | 14. Oriental Weave | DON'T BUY | DNB | YES | 55% | MIS | MIS | MIS | MIS | MIS | Attn | 0.74 | 0.68 |
| 604 | 2025-03-02 | 04. Emaar Misr | DON'T BUY | BUY | NO | 51% | MIS | MIS | MIS | MIS | MIS | Attn | 0.82 | 0.83 |
| 605 | 2025-03-03 | 08. GB Corp | DON'T BUY | DNB | YES | 58% | MIS | MIS | MIS | MIS | MIS | Attn | 0.81 | 0.78 |
| 606 | 2025-03-09 | 01. Palm Hills | DON'T BUY | DNB | YES | 53% | MIS | MIS | MIS | MIS | MIS | G×I | 0.66 | 0.78 |
| 607 | 2025-03-18 | 11. ARCC | BUY | BUY | YES | 52% | WEK | WEK | WEK | WEK | WEK | Attn | 0.24 | 0.25 |
| 608 | 2025-03-25 | 19. Telecom Egypt | DON'T BUY | DNB | YES | 63% | MIS | MIS | MIS | MIS | MIS | Attn | 0.66 | 0.66 |
| 609 | 2025-03-25 | 31. Credit Agricol | DON'T BUY | BUY | NO | 57% | MIS | MIS | MIS | MIS | MIS | Attn | 0.73 | 0.62 |
| 610 | 2025-03-27 | 24. Juhayna | DON'T BUY | BUY | NO | 52% | MIS | MIS | MIS | MIS | MIS | Attn | 0.78 | 0.78 |
| 611 | 2025-03-27 | 15. TMG Holding | BUY | DNB | NO | 53% | ADQ | ADQ | ADQ | WEK | WEK | Attn | 0.43 | 0.34 |
| 612 | 2025-04-09 | 14. Oriental Weave | DON'T BUY | BUY | NO | 56% | MIS | MIS | MIS | MIS | MIS | G×I | 0.63 | 0.54 |
| 613 | 2025-04-10 | 01. Palm Hills | DON'T BUY | BUY | NO | 52% | MIS | MIS | MIS | WEK | MIS | CAM | 0.55 | 0.37 |
| 614 | 2025-04-14 | 05. Beltone Holdin | BUY | BUY | YES | 54% | STR | STR | STR | ADQ | STR | Attn | 0.45 | 0.36 |
| 615 | 2025-04-16 | 09. Raya | DON'T BUY | BUY | NO | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.81 | 0.83 |
| 616 | 2025-04-22 | 09. Raya | BUY | BUY | YES | 51% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.39 | 0.19 |
| 617 | 2025-04-29 | 15. TMG Holding | BUY | BUY | YES | 54% | ADQ | ADQ | WEK | WEK | WEK | Attn | 0.41 | 0.34 |
| 618 | 2025-05-05 | 18. Abou Kir Ferti | DON'T BUY | BUY | NO | 52% | MIS | MIS | MIS | MIS | MIS | Attn | 0.76 | 0.76 |
| 619 | 2025-05-08 | 15. TMG Holding | BUY | DNB | NO | 53% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.64 | 0.50 |
| 620 | 2025-05-11 | 02. AMOC | DON'T BUY | DNB | YES | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.75 | 0.71 |
| 621 | 2025-05-11 | 20. Sidi Kerir Pet | DON'T BUY | BUY | NO | 55% | MIS | MIS | MIS | MIS | MIS | Attn | 0.71 | 0.71 |
| 622 | 2025-05-12 | 21. Mopco | DON'T BUY | DNB | YES | 66% | MIS | MIS | MIS | MIS | ADQ | Roll | 0.76 | 0.76 |
| 623 | 2025-05-12 | 25. Abu Dhabi Isla | DON'T BUY | BUY | NO | 58% | MIS | MIS | MIS | MIS | MIS | Attn | 0.80 | 0.76 |
| 624 | 2025-05-13 | 19. Telecom Egypt | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | MIS | MIS | G×I | 0.84 | 0.75 |
| 625 | 2025-05-14 | 30. CIB | DON'T BUY | DNB | YES | 57% | MIS | MIS | MIS | MIS | MIS | CAM | 0.75 | 0.77 |
| 626 | 2025-05-15 | 05. Beltone Holdin | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | MIS | MIS | Attn | 0.67 | 0.75 |
| 627 | 2025-05-18 | 12. Orascom Develo | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | MIS | MIS | IG | 0.82 | 0.84 |
| 628 | 2025-05-18 | 04. Emaar Misr | DON'T BUY | BUY | NO | 66% | WEK | MIS | MIS | MIS | MIS | Attn | 0.74 | 0.81 |
| 629 | 2025-05-18 | 01. Palm Hills | DON'T BUY | DNB | YES | 54% | MIS | MIS | MIS | MIS | MIS | Attn | 0.78 | 0.74 |
| 630 | 2025-05-19 | 09. Raya | BUY | BUY | YES | 54% | STR | STR | ADQ | STR | STR | Attn | 0.75 | 0.66 |
| 631 | 2025-05-20 | 15. TMG Holding | BUY | DNB | NO | 51% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.46 | 0.46 |
| 632 | 2025-05-20 | 05. Beltone Holdin | BUY | BUY | YES | 53% | WEK | WEK | WEK | MIS | WEK | Attn | 0.48 | 0.38 |
| 633 | 2025-05-21 | 27. Eastern Co | DON'T BUY | DNB | YES | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.80 | 0.80 |
| 634 | 2025-05-28 | 30. CIB | BUY | BUY | YES | 54% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.52 | 0.30 |
| 635 | 2025-05-28 | 24. Juhayna | BUY | DNB | NO | 54% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.52 | 0.30 |
| 636 | 2025-06-01 | 11. ARCC | DON'T BUY | BUY | NO | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.78 | 0.78 |
| 637 | 2025-06-02 | 05. Beltone Holdin | DON'T BUY | DNB | YES | 55% | MIS | MIS | MIS | MIS | MIS | Attn | 0.33 | 0.25 |
| 638 | 2025-06-11 | 15. TMG Holding | BUY | DNB | NO | 55% | WEK | WEK | ADQ | ADQ | WEK | IG | 0.46 | 0.50 |
| 639 | 2025-06-22 | 05. Beltone Holdin | BUY | BUY | YES | 52% | ADQ | ADQ | ADQ | ADQ | ADQ | CAM | 0.59 | 0.46 |
| 640 | 2025-06-23 | 09. Raya | BUY | BUY | YES | 54% | ADQ | ADQ | WEK | ADQ | ADQ | Attn | 0.31 | 0.34 |
| 641 | 2025-07-02 | 31. Credit Agricol | BUY | DNB | NO | 51% | WEK | WEK | WEK | WEK | WEK | Attn | 0.53 | 0.15 |
| 642 | 2025-07-02 | 14. Oriental Weave | BUY | DNB | NO | 50% | WEK | ADQ | WEK | WEK | WEK | G×I | 0.24 | 0.19 |
| 643 | 2025-07-06 | 05. Beltone Holdin | BUY | DNB | NO | 50% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.28 | 0.22 |
| 644 | 2025-07-07 | 24. Juhayna | BUY | BUY | YES | 52% | WEK | ADQ | ADQ | WEK | WEK | G×I | 0.33 | 0.33 |
| 645 | 2025-07-22 | 30. CIB | DON'T BUY | BUY | NO | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.72 | 0.72 |
| 646 | 2025-07-30 | 31. Credit Agricol | DON'T BUY | BUY | NO | 64% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.83 | 0.76 |
| 647 | 2025-07-31 | 21. Mopco | DON'T BUY | BUY | NO | 58% | MIS | MIS | MIS | MIS | MIS | Attn | 0.81 | 0.77 |
| 648 | 2025-07-31 | 02. AMOC | DON'T BUY | DNB | YES | 50% | MIS | MIS | MIS | MIS | MIS | CAM | 0.77 | 0.70 |
| 649 | 2025-07-31 | 18. Abou Kir Ferti | DON'T BUY | BUY | NO | 62% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.81 | 0.72 |
| 650 | 2025-08-05 | 14. Oriental Weave | BUY | DNB | NO | 54% | WEK | WEK | WEK | WEK | WEK | Attn | 0.31 | 0.14 |
| 651 | 2025-08-07 | 09. Raya | BUY | BUY | YES | 56% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.37 | 0.36 |
| 652 | 2025-08-10 | 23. Misr Cement | DON'T BUY | DNB | YES | 57% | MIS | MIS | MIS | MIS | MIS | CAM | 0.81 | 0.76 |
| 653 | 2025-08-10 | 21. Mopco | BUY | BUY | YES | 56% | ADQ | ADQ | ADQ | ADQ | ADQ | Attn | 0.34 | 0.35 |
| 654 | 2025-08-11 | 25. Abu Dhabi Isla | DON'T BUY | BUY | NO | 53% | MIS | MIS | MIS | MIS | MIS | Attn | 0.67 | 0.67 |
| 655 | 2025-08-12 | 15. TMG Holding | BUY | DNB | NO | 51% | ADQ | STR | STR | STR | STR | G×I | 0.67 | 0.76 |
| 656 | 2025-08-12 | 05. Beltone Holdin | BUY | DNB | NO | 52% | STR | STR | STR | STR | STR | CAM | 0.78 | 0.76 |
| 657 | 2025-08-13 | 12. Orascom Develo | DON'T BUY | BUY | NO | 57% | MIS | MIS | MIS | MIS | MIS | Attn | 0.74 | 0.80 |
| 658 | 2025-08-17 | 14. Oriental Weave | DON'T BUY | DNB | YES | 57% | MIS | MIS | MIS | MIS | MIS | Attn | 0.76 | 0.75 |
| 659 | 2025-08-17 | 01. Palm Hills | BUY | DNB | NO | 50% | ADQ | ADQ | ADQ | STR | ADQ | CAM | 0.78 | 0.77 |
| 660 | 2025-08-17 | 08. GB Corp | BUY | BUY | YES | 53% | STR | STR | STR | STR | STR | CAM | 0.55 | 0.78 |
| 661 | 2025-08-17 | 19. Telecom Egypt | DON'T BUY | BUY | NO | 59% | MIS | MIS | MIS | MIS | MIS | Attn | 0.85 | 0.76 |
| 662 | 2025-08-18 | 04. Emaar Misr | DON'T BUY | DNB | YES | 61% | MIS | ADQ | ADQ | MIS | MIS | G×I | 0.82 | 0.83 |
| 663 | 2025-08-18 | 24. Juhayna | DON'T BUY | DNB | YES | 55% | MIS | MIS | MIS | MIS | MIS | G×I | 0.78 | 0.71 |
| 664 | 2025-08-19 | 09. Raya | DON'T BUY | DNB | YES | 57% | MIS | MIS | MIS | MIS | MIS | IG | 0.82 | 0.81 |
| 665 | 2025-08-19 | 10. EKHOA | DON'T BUY | DNB | YES | 54% | MIS | MIS | MIS | MIS | MIS | G×I | 0.51 | 0.66 |
| 666 | 2025-08-19 | 17. EKHO | DON'T BUY | DNB | YES | 54% | MIS | MIS | MIS | MIS | MIS | G×I | 0.51 | 0.66 |
| 667 | 2025-08-20 | 05. Beltone Holdin | BUY | DNB | NO | 52% | MIS | ADQ | MIS | ADQ | ADQ | CAM | 0.29 | 0.31 |
| 668 | 2025-08-24 | 19. Telecom Egypt | BUY | BUY | YES | 56% | ADQ | ADQ | ADQ | WEK | ADQ | Attn | 0.29 | 0.14 |
| 669 | 2025-08-31 | 09. Raya | DON'T BUY | BUY | NO | 56% | MIS | MIS | MIS | MIS | MIS | CAM | 0.73 | 0.60 |
| 670 | 2025-09-01 | 08. GB Corp | DON'T BUY | DNB | YES | 51% | MIS | MIS | MIS | WEK | MIS | CAM | 0.49 | 0.30 |
| 671 | 2025-09-07 | 12. Orascom Develo | DON'T BUY | DNB | YES | 59% | MIS | MIS | MIS | MIS | MIS | Attn | 0.53 | 0.47 |
| 672 | 2025-09-07 | 04. Emaar Misr | DON'T BUY | BUY | NO | 55% | WEK | WEK | WEK | WEK | WEK | Attn | 0.70 | 0.51 |
| 673 | 2025-09-07 | 09. Raya | DON'T BUY | BUY | NO | 51% | MIS | MIS | MIS | WEK | MIS | CAM | 0.51 | 0.29 |
| 674 | 2025-09-07 | 19. Telecom Egypt | DON'T BUY | BUY | NO | 58% | MIS | MIS | MIS | WEK | MIS | CAM | 0.64 | 0.41 |
| 675 | 2025-09-17 | 09. Raya | DON'T BUY | DNB | YES | 52% | MIS | MIS | MIS | WEK | MIS | CAM | 0.53 | 0.34 |
| 676 | 2025-09-28 | 02. AMOC | DON'T BUY | DNB | YES | 59% | MIS | MIS | MIS | MIS | MIS | Attn | 0.66 | 0.65 |
| 677 | 2025-09-28 | 30. CIB | DON'T BUY | BUY | NO | 57% | MIS | MIS | MIS | WEK | MIS | CAM | 0.74 | 0.51 |
| 678 | 2025-10-01 | 19. Telecom Egypt | DON'T BUY | DNB | YES | 52% | WEK | MIS | MIS | ADQ | MIS | CAM | 0.36 | 0.21 |
| 679 | 2025-10-06 | 01. Palm Hills | DON'T BUY | DNB | YES | 56% | MIS | MIS | MIS | MIS | MIS | CAM | 0.68 | 0.48 |
| 680 | 2025-10-07 | 30. CIB | BUY | BUY | YES | 51% | WEK | WEK | WEK | WEK | WEK | Attn | 0.34 | 0.42 |