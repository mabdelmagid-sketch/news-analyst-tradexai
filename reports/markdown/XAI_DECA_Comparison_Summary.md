# DECA vs. Existing XAI Methods — 2025 Holdout

**Rows:** 93  |  **Date:** 2026-05-16  |  **Model:** FinBERT fine-tuned

## Algorithm

**DECA (Dual-Space Eigenpath Contrastive Attribution)**

For each token position i:
```
lambda_i  = ||grad log P(c*|x)_i||^2 / ||grad log P(c_bar|x)_i||^2
deviation = ||x_i - mean(x)||
DECA_i    = max(lambda_i - 1, 0) * deviation_i
```
- **lambda_i > 1**: gradient stronger for predicted class than contrastive class
- **lambda_i < 1**: token supports the alternative class (adversarial — scored zero)
- **deviation_i**: manifold weight preventing noise from flat embeddings dominating

---

## Verdict Distribution

| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout | **DECA** |
|---------|-----------|-----------|-------------|---------|---------|----------|
| STRONG | 5 (5%) | 7 (8%) | 5 (5%) | 6 (6%) | 6 (6%) | 6 (6%) |
| ADEQUATE | 22 (24%) | 22 (24%) | 22 (24%) | 17 (18%) | 20 (22%) | 22 (24%) |
| WEAK | 15 (16%) | 11 (12%) | 13 (14%) | 23 (25%) | 16 (17%) | 17 (18%) |
| MISLEADING | 51 (55%) | 53 (57%) | 53 (57%) | 47 (51%) | 51 (55%) | 48 (52%) |

## Average Alignment Score

| Method | Avg Alignment | % Misleading |
|--------|--------------|--------------|
| attention | 0.3909 | 54.8% |
| grad_input | 0.3748 | 57.0% |
| integ_grad | 0.3783 | 57.0% |
| gradcam | 0.3716 | 50.5% |
| rollout | 0.3659 | 54.8% |
| **deca** | 0.3790 | 51.6% |

## DECA Faithfulness Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Comprehensiveness | 0.0089 | Higher is better |
| Sufficiency | 0.0036 | Lower is better |
| Mean Lambda | 1.1281 | Average eigenvalue ratio |
| % Discriminative Tokens | 38.1% | Fraction with lambda > 1 |

## Novelty: What Existing Methods Miss

| Property | Integ Grads | Attention | GradCAM | **DECA** |
|----------|-------------|-----------|---------|----------|
| Contrastive vs. specific alternative | No | No | No | **Yes** |
| Ratio of curvatures (not single gradient) | No | No | No | **Yes** |
| Manifold-aware deviation weighting | No | No | No | **Yes** |
| Adversarial token identification | No | No | No | **Yes** |

---

## Per-Row Results

| idx | Company | Signal | True | Conf | Attn | G×I | IG | CAM | Roll | **DECA** | λ_mean |
|-----|---------|--------|------|------|------|-----|----|-----|------|----------|--------|
| 588 | 09. Raya | BUY | 0 | 55% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 1.29 |
| 589 | 14. Oriental Weave | BUY | 0 | 54% | WEK | WEK | WEK | ADQ | WEK | **WEK** | 1.37 |
| 590 | 05. Beltone Holdin | BUY | 0 | 51% | ADQ | WEK | ADQ | ADQ | WEK | **ADQ** | 1.17 |
| 591 | 09. Raya | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | WEK | **MIS** | 1.06 |
| 592 | 02. AMOC | DON'T BUY | 0 | 51% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.49 |
| 593 | 05. Beltone Holdin | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.19 |
| 594 | 05. Beltone Holdin | BUY | 0 | 56% | STR | STR | STR | STR | STR | **STR** | 1.15 |
| 595 | 31. Credit Agricol | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.20 |
| 596 | 18. Abou Kir Ferti | BUY | 1 | 51% | ADQ | STR | ADQ | ADQ | ADQ | **STR** | 1.11 |
| 597 | 25. Abu Dhabi Isla | DON'T BUY | 0 | 58% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.74 |
| 598 | 05. Beltone Holdin | BUY | 0 | 57% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 1.52 |
| 599 | 15. TMG Holding | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.83 |
| 600 | 24. Juhayna | BUY | 0 | 51% | ADQ | WEK | WEK | ADQ | ADQ | **ADQ** | 1.35 |
| 601 | 01. Palm Hills | DON'T BUY | 1 | 59% | WEK | WEK | WEK | WEK | WEK | **WEK** | 0.89 |
| 602 | 19. Telecom Egypt | DON'T BUY | 0 | 60% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.33 |
| 603 | 14. Oriental Weave | DON'T BUY | 0 | 55% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.68 |
| 604 | 04. Emaar Misr | DON'T BUY | 1 | 51% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.81 |
| 605 | 08. GB Corp | DON'T BUY | 0 | 58% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.20 |
| 606 | 01. Palm Hills | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 2.38 |
| 607 | 11. ARCC | BUY | 1 | 52% | WEK | WEK | WEK | WEK | WEK | **WEK** | 1.85 |
| 608 | 19. Telecom Egypt | DON'T BUY | 0 | 63% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.04 |
| 609 | 31. Credit Agricol | DON'T BUY | 1 | 57% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.08 |
| 610 | 24. Juhayna | DON'T BUY | 1 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.79 |
| 611 | 15. TMG Holding | BUY | 0 | 53% | ADQ | ADQ | ADQ | WEK | WEK | **WEK** | 1.60 |
| 612 | 14. Oriental Weave | DON'T BUY | 1 | 56% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.64 |
| 613 | 01. Palm Hills | DON'T BUY | 1 | 52% | MIS | MIS | MIS | WEK | MIS | **MIS** | 1.57 |
| 614 | 05. Beltone Holdin | BUY | 1 | 54% | STR | STR | STR | ADQ | STR | **STR** | 1.71 |
| 615 | 09. Raya | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.39 |
| 616 | 09. Raya | BUY | 1 | 51% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 2.94 |
| 617 | 15. TMG Holding | BUY | 1 | 54% | ADQ | ADQ | WEK | WEK | WEK | **WEK** | 1.91 |
| 618 | 18. Abou Kir Ferti | DON'T BUY | 1 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.88 |
| 619 | 15. TMG Holding | BUY | 0 | 53% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 1.69 |
| 620 | 02. AMOC | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.17 |
| 621 | 20. Sidi Kerir Pet | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.78 |
| 622 | 21. Mopco | DON'T BUY | 0 | 66% | MIS | MIS | MIS | MIS | ADQ | **ADQ** | 0.81 |
| 623 | 25. Abu Dhabi Isla | DON'T BUY | 1 | 58% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.79 |
| 624 | 19. Telecom Egypt | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.43 |
| 625 | 30. CIB | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.25 |
| 626 | 05. Beltone Holdin | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.56 |
| 627 | 12. Orascom Develo | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.74 |
| 628 | 04. Emaar Misr | DON'T BUY | 1 | 66% | WEK | MIS | MIS | MIS | MIS | **MIS** | 0.84 |
| 629 | 01. Palm Hills | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.62 |
| 630 | 09. Raya | BUY | 1 | 54% | STR | STR | ADQ | STR | STR | **ADQ** | 0.87 |
| 631 | 15. TMG Holding | BUY | 0 | 51% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 1.41 |
| 632 | 05. Beltone Holdin | BUY | 1 | 53% | WEK | WEK | WEK | MIS | WEK | **WEK** | 1.75 |
| 633 | 27. Eastern Co | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.38 |
| 634 | 30. CIB | BUY | 1 | 54% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 0.94 |
| 635 | 24. Juhayna | BUY | 0 | 54% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 0.94 |
| 636 | 11. ARCC | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.86 |
| 637 | 05. Beltone Holdin | DON'T BUY | 0 | 55% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.78 |
| 638 | 15. TMG Holding | BUY | 0 | 55% | WEK | WEK | ADQ | ADQ | WEK | **WEK** | 1.84 |
| 639 | 05. Beltone Holdin | BUY | 1 | 52% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 1.34 |
| 640 | 09. Raya | BUY | 1 | 54% | ADQ | ADQ | WEK | ADQ | ADQ | **ADQ** | 1.92 |
| 641 | 31. Credit Agricol | BUY | 0 | 51% | WEK | WEK | WEK | WEK | WEK | **WEK** | 3.03 |
| 642 | 14. Oriental Weave | BUY | 0 | 50% | WEK | ADQ | WEK | WEK | WEK | **ADQ** | 2.60 |
| 643 | 05. Beltone Holdin | BUY | 0 | 50% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 4.36 |
| 644 | 24. Juhayna | BUY | 1 | 52% | WEK | ADQ | ADQ | WEK | WEK | **ADQ** | 1.67 |
| 645 | 30. CIB | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS | **MIS** | 1.07 |
| 646 | 31. Credit Agricol | DON'T BUY | 1 | 64% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 0.54 |
| 647 | 21. Mopco | DON'T BUY | 1 | 58% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.23 |
| 648 | 02. AMOC | DON'T BUY | 0 | 50% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.68 |
| 649 | 18. Abou Kir Ferti | DON'T BUY | 1 | 62% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 0.21 |
| 650 | 14. Oriental Weave | BUY | 0 | 54% | WEK | WEK | WEK | WEK | WEK | **WEK** | 2.29 |
| 651 | 09. Raya | BUY | 1 | 56% | ADQ | ADQ | ADQ | ADQ | ADQ | **WEK** | 0.99 |
| 652 | 23. Misr Cement | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.50 |
| 653 | 21. Mopco | BUY | 1 | 56% | ADQ | ADQ | ADQ | ADQ | ADQ | **ADQ** | 1.13 |
| 654 | 25. Abu Dhabi Isla | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS | **WEK** | 0.42 |
| 655 | 15. TMG Holding | BUY | 0 | 51% | ADQ | STR | STR | STR | STR | **STR** | 1.87 |
| 656 | 05. Beltone Holdin | BUY | 0 | 52% | STR | STR | STR | STR | STR | **STR** | 2.25 |
| 657 | 12. Orascom Develo | DON'T BUY | 1 | 57% | MIS | MIS | MIS | MIS | MIS | **WEK** | 0.28 |
| 658 | 14. Oriental Weave | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.76 |
| 659 | 01. Palm Hills | BUY | 0 | 50% | ADQ | ADQ | ADQ | STR | ADQ | **ADQ** | 2.18 |
| 660 | 08. GB Corp | BUY | 1 | 53% | STR | STR | STR | STR | STR | **STR** | 2.59 |
| 661 | 19. Telecom Egypt | DON'T BUY | 1 | 59% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.96 |
| 662 | 04. Emaar Misr | DON'T BUY | 0 | 61% | MIS | ADQ | ADQ | WEK | WEK | **WEK** | 0.47 |
| 663 | 24. Juhayna | DON'T BUY | 0 | 55% | WEK | MIS | WEK | MIS | MIS | **MIS** | 0.36 |
| 664 | 09. Raya | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.87 |
| 665 | 10. EKHOA | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.58 |
| 666 | 17. EKHO | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.58 |
| 667 | 05. Beltone Holdin | BUY | 0 | 52% | MIS | ADQ | MIS | ADQ | ADQ | **ADQ** | 2.17 |
| 668 | 19. Telecom Egypt | BUY | 1 | 56% | ADQ | ADQ | ADQ | WEK | ADQ | **ADQ** | 1.30 |
| 669 | 09. Raya | DON'T BUY | 1 | 56% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.66 |
| 670 | 08. GB Corp | DON'T BUY | 0 | 51% | MIS | MIS | MIS | WEK | MIS | **WEK** | 0.57 |
| 671 | 12. Orascom Develo | DON'T BUY | 0 | 59% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.86 |
| 672 | 04. Emaar Misr | DON'T BUY | 1 | 55% | WEK | WEK | WEK | WEK | WEK | **WEK** | 0.31 |
| 673 | 09. Raya | DON'T BUY | 1 | 51% | MIS | MIS | MIS | WEK | MIS | **MIS** | 1.63 |
| 674 | 19. Telecom Egypt | DON'T BUY | 1 | 58% | MIS | MIS | MIS | WEK | MIS | **MIS** | 0.65 |
| 675 | 09. Raya | DON'T BUY | 0 | 52% | MIS | MIS | MIS | WEK | MIS | **MIS** | 0.92 |
| 676 | 02. AMOC | DON'T BUY | 0 | 59% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.89 |
| 677 | 30. CIB | DON'T BUY | 1 | 57% | WEK | MIS | MIS | WEK | MIS | **MIS** | 1.09 |
| 678 | 19. Telecom Egypt | DON'T BUY | 0 | 52% | WEK | MIS | MIS | ADQ | MIS | **WEK** | 0.72 |
| 679 | 01. Palm Hills | DON'T BUY | 0 | 56% | MIS | MIS | MIS | MIS | MIS | **MIS** | 0.77 |
| 680 | 30. CIB | BUY | 1 | 51% | WEK | WEK | WEK | WEK | WEK | **WEK** | 1.05 |