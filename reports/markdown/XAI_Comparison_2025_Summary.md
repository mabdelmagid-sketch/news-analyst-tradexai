# XAI Algorithm Comparison — 2025 Test Rows

**Rows:** 93  |  **Date:** 2026-05-08  |  **Model:** FinBERT fine-tuned

**Methods compared:**
1. **Attention** — last-layer CLS attention row (baseline)
2. **Gradient x Input** — gradient of logit × embedding (fast causal)
3. **Integrated Gradients** — 50-step path integral from zero baseline
4. **GradCAM** — gradient w.r.t. last hidden layer activations
5. **Attention Rollout** — attention propagated through all 12 layers

---

## Verdict Distribution

| Verdict | Attention | Grad×Input | Integ Grads | GradCAM | Rollout |
|---------|-----------|-----------|-------------|---------|---------|
| STRONG | 5 (5%) | 7 (8%) | 5 (5%) | 6 (6%) | 6 (6%) |
| ADEQUATE | 22 (24%) | 22 (24%) | 22 (24%) | 17 (18%) | 20 (22%) |
| WEAK | 15 (16%) | 11 (12%) | 13 (14%) | 23 (25%) | 16 (17%) |
| MISLEADING | 51 (55%) | 53 (57%) | 53 (57%) | 47 (51%) | 51 (55%) |

## Average Alignment Score (0=worst, 1=best)

| Method | Avg Alignment | % Misleading |
|--------|--------------|--------------|
| attention | 0.3909 | 54.8% |
| grad_input | 0.3748 | 57.0% |
| integ_grad | 0.3783 | 57.0% |
| gradcam | 0.3716 | 50.5% |
| rollout | 0.3659 | 54.8% |

## Best Method Per Row

| Method | Times Best |
|--------|-----------|
| attention | 61 |
| gradcam | 17 |
| grad_input | 10 |
| integ_grad | 3 |
| rollout | 2 |

## Per-Row Results

| idx | Company | Signal | True | Conf | Attn | G×I | IG | CAM | Roll |
|-----|---------|--------|------|------|------|-----|----|-----|------|
| 588 | 09. Raya | BUY | 0 | 55% | ADQ | ADQ | ADQ | WEK | ADQ |
| 589 | 14. Oriental Weave | BUY | 0 | 54% | WEK | WEK | WEK | ADQ | WEK |
| 590 | 05. Beltone Holdin | BUY | 0 | 51% | ADQ | WEK | ADQ | ADQ | WEK |
| 591 | 09. Raya | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | WEK |
| 592 | 02. AMOC | DON'T BUY | 0 | 51% | MIS | MIS | MIS | MIS | MIS |
| 593 | 05. Beltone Holdin | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | MIS |
| 594 | 05. Beltone Holdin | BUY | 0 | 56% | STR | STR | STR | STR | STR |
| 595 | 31. Credit Agricol | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS |
| 596 | 18. Abou Kir Ferti | BUY | 1 | 51% | ADQ | STR | ADQ | ADQ | ADQ |
| 597 | 25. Abu Dhabi Isla | DON'T BUY | 0 | 58% | MIS | MIS | MIS | MIS | MIS |
| 598 | 05. Beltone Holdin | BUY | 0 | 57% | ADQ | ADQ | ADQ | WEK | ADQ |
| 599 | 15. TMG Holding | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS |
| 600 | 24. Juhayna | BUY | 0 | 51% | ADQ | WEK | WEK | ADQ | ADQ |
| 601 | 01. Palm Hills | DON'T BUY | 1 | 59% | WEK | WEK | WEK | WEK | WEK |
| 602 | 19. Telecom Egypt | DON'T BUY | 0 | 60% | MIS | MIS | MIS | MIS | MIS |
| 603 | 14. Oriental Weave | DON'T BUY | 0 | 55% | MIS | MIS | MIS | MIS | MIS |
| 604 | 04. Emaar Misr | DON'T BUY | 1 | 51% | MIS | MIS | MIS | MIS | MIS |
| 605 | 08. GB Corp | DON'T BUY | 0 | 58% | MIS | MIS | MIS | MIS | MIS |
| 606 | 01. Palm Hills | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS |
| 607 | 11. ARCC | BUY | 1 | 52% | WEK | WEK | WEK | WEK | WEK |
| 608 | 19. Telecom Egypt | DON'T BUY | 0 | 63% | MIS | MIS | MIS | MIS | MIS |
| 609 | 31. Credit Agricol | DON'T BUY | 1 | 57% | MIS | MIS | MIS | MIS | MIS |
| 610 | 24. Juhayna | DON'T BUY | 1 | 52% | MIS | MIS | MIS | MIS | MIS |
| 611 | 15. TMG Holding | BUY | 0 | 53% | ADQ | ADQ | ADQ | WEK | WEK |
| 612 | 14. Oriental Weave | DON'T BUY | 1 | 56% | MIS | MIS | MIS | MIS | MIS |
| 613 | 01. Palm Hills | DON'T BUY | 1 | 52% | MIS | MIS | MIS | WEK | MIS |
| 614 | 05. Beltone Holdin | BUY | 1 | 54% | STR | STR | STR | ADQ | STR |
| 615 | 09. Raya | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS |
| 616 | 09. Raya | BUY | 1 | 51% | ADQ | ADQ | ADQ | WEK | ADQ |
| 617 | 15. TMG Holding | BUY | 1 | 54% | ADQ | ADQ | WEK | WEK | WEK |
| 618 | 18. Abou Kir Ferti | DON'T BUY | 1 | 52% | MIS | MIS | MIS | MIS | MIS |
| 619 | 15. TMG Holding | BUY | 0 | 53% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 620 | 02. AMOC | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS |
| 621 | 20. Sidi Kerir Pet | DON'T BUY | 1 | 55% | MIS | MIS | MIS | MIS | MIS |
| 622 | 21. Mopco | DON'T BUY | 0 | 66% | MIS | MIS | MIS | MIS | ADQ |
| 623 | 25. Abu Dhabi Isla | DON'T BUY | 1 | 58% | MIS | MIS | MIS | MIS | MIS |
| 624 | 19. Telecom Egypt | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS |
| 625 | 30. CIB | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS |
| 626 | 05. Beltone Holdin | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS |
| 627 | 12. Orascom Develo | DON'T BUY | 0 | 52% | MIS | MIS | MIS | MIS | MIS |
| 628 | 04. Emaar Misr | DON'T BUY | 1 | 66% | WEK | MIS | MIS | MIS | MIS |
| 629 | 01. Palm Hills | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS |
| 630 | 09. Raya | BUY | 1 | 54% | STR | STR | ADQ | STR | STR |
| 631 | 15. TMG Holding | BUY | 0 | 51% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 632 | 05. Beltone Holdin | BUY | 1 | 53% | WEK | WEK | WEK | MIS | WEK |
| 633 | 27. Eastern Co | DON'T BUY | 0 | 53% | MIS | MIS | MIS | MIS | MIS |
| 634 | 30. CIB | BUY | 1 | 54% | ADQ | ADQ | ADQ | WEK | ADQ |
| 635 | 24. Juhayna | BUY | 0 | 54% | ADQ | ADQ | ADQ | WEK | ADQ |
| 636 | 11. ARCC | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS |
| 637 | 05. Beltone Holdin | DON'T BUY | 0 | 55% | MIS | MIS | MIS | MIS | MIS |
| 638 | 15. TMG Holding | BUY | 0 | 55% | WEK | WEK | ADQ | ADQ | WEK |
| 639 | 05. Beltone Holdin | BUY | 1 | 52% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 640 | 09. Raya | BUY | 1 | 54% | ADQ | ADQ | WEK | ADQ | ADQ |
| 641 | 31. Credit Agricol | BUY | 0 | 51% | WEK | WEK | WEK | WEK | WEK |
| 642 | 14. Oriental Weave | BUY | 0 | 50% | WEK | ADQ | WEK | WEK | WEK |
| 643 | 05. Beltone Holdin | BUY | 0 | 50% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 644 | 24. Juhayna | BUY | 1 | 52% | WEK | ADQ | ADQ | WEK | WEK |
| 645 | 30. CIB | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS |
| 646 | 31. Credit Agricol | DON'T BUY | 1 | 64% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 647 | 21. Mopco | DON'T BUY | 1 | 58% | MIS | MIS | MIS | MIS | MIS |
| 648 | 02. AMOC | DON'T BUY | 0 | 50% | MIS | MIS | MIS | MIS | MIS |
| 649 | 18. Abou Kir Ferti | DON'T BUY | 1 | 62% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 650 | 14. Oriental Weave | BUY | 0 | 54% | WEK | WEK | WEK | WEK | WEK |
| 651 | 09. Raya | BUY | 1 | 56% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 652 | 23. Misr Cement | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS |
| 653 | 21. Mopco | BUY | 1 | 56% | ADQ | ADQ | ADQ | ADQ | ADQ |
| 654 | 25. Abu Dhabi Isla | DON'T BUY | 1 | 53% | MIS | MIS | MIS | MIS | MIS |
| 655 | 15. TMG Holding | BUY | 0 | 51% | ADQ | STR | STR | STR | STR |
| 656 | 05. Beltone Holdin | BUY | 0 | 52% | STR | STR | STR | STR | STR |
| 657 | 12. Orascom Develo | DON'T BUY | 1 | 57% | MIS | MIS | MIS | MIS | MIS |
| 658 | 14. Oriental Weave | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS |
| 659 | 01. Palm Hills | BUY | 0 | 50% | ADQ | ADQ | ADQ | STR | ADQ |
| 660 | 08. GB Corp | BUY | 1 | 53% | STR | STR | STR | STR | STR |
| 661 | 19. Telecom Egypt | DON'T BUY | 1 | 59% | MIS | MIS | MIS | MIS | MIS |
| 662 | 04. Emaar Misr | DON'T BUY | 0 | 61% | MIS | ADQ | ADQ | WEK | WEK |
| 663 | 24. Juhayna | DON'T BUY | 0 | 55% | WEK | MIS | WEK | MIS | MIS |
| 664 | 09. Raya | DON'T BUY | 0 | 57% | MIS | MIS | MIS | MIS | MIS |
| 665 | 10. EKHOA | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS |
| 666 | 17. EKHO | DON'T BUY | 0 | 54% | MIS | MIS | MIS | MIS | MIS |
| 667 | 05. Beltone Holdin | BUY | 0 | 52% | MIS | ADQ | MIS | ADQ | ADQ |
| 668 | 19. Telecom Egypt | BUY | 1 | 56% | ADQ | ADQ | ADQ | WEK | ADQ |
| 669 | 09. Raya | DON'T BUY | 1 | 56% | MIS | MIS | MIS | MIS | MIS |
| 670 | 08. GB Corp | DON'T BUY | 0 | 51% | MIS | MIS | MIS | WEK | MIS |
| 671 | 12. Orascom Develo | DON'T BUY | 0 | 59% | MIS | MIS | MIS | MIS | MIS |
| 672 | 04. Emaar Misr | DON'T BUY | 1 | 55% | WEK | WEK | WEK | WEK | WEK |
| 673 | 09. Raya | DON'T BUY | 1 | 51% | MIS | MIS | MIS | WEK | MIS |
| 674 | 19. Telecom Egypt | DON'T BUY | 1 | 58% | MIS | MIS | MIS | WEK | MIS |
| 675 | 09. Raya | DON'T BUY | 0 | 52% | MIS | MIS | MIS | WEK | MIS |
| 676 | 02. AMOC | DON'T BUY | 0 | 59% | MIS | MIS | MIS | MIS | MIS |
| 677 | 30. CIB | DON'T BUY | 1 | 57% | WEK | MIS | MIS | WEK | MIS |
| 678 | 19. Telecom Egypt | DON'T BUY | 0 | 52% | WEK | MIS | MIS | ADQ | MIS |
| 679 | 01. Palm Hills | DON'T BUY | 0 | 56% | MIS | MIS | MIS | MIS | MIS |
| 680 | 30. CIB | BUY | 1 | 51% | WEK | WEK | WEK | WEK | WEK |