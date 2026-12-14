# Five-minute presentation guide

**Suggested title: Who gets flagged for repayment risk? A Home Credit fairness audit**

Plan for 4 minutes 40 seconds at a natural pace. The remaining 20 seconds allow for transitions. Export the slides as a PDF and record the presentation at normal speed. The sections below include the on-screen content and suggested narration. Use the original PNGs so the chart labels stay legible.

## 1 · Who bears the cost of an error?  |  0:00–0:30

**On screen** — Title, presenter names and one question. “Among applicants with no recorded repayment difficulty, who would still be rejected?”

**Say** — “Imagine applying for a loan, getting flagged as high risk, and then making your early payments without a recorded problem. We wanted to know how often a risk model would make that kind of mistake, and whether it happens more often for particular groups. We audited James Dellinger's LightGBM solution to the Home Credit competition.”

## 2 · From a risk score to a simulated decision  |  0:30–1:15

**On screen** — 307,511 labeled applications · five stratified 60/20/20 splits · held-out ROC–AUC 0.7933. Show the rule “Score ≥ threshold → simulated rejection.”

**Say** — “The model combines application details with records of previous loans, payments and credit history. It estimates the risk of early repayment difficulty. We chose a cutoff on validation data that gives equal weight to correctly identifying each outcome. Every group within a model faced the same cutoff. We then measured errors on held-out applications. The model ranked risk fairly well, with an AUC of about 0.79. To understand the cost of using that ranking, we looked at who crossed the cutoff.”

## 3 · Age changes which error is most common  |  1:15–2:00

**On screen** — [Age trade-off chart](age_tradeoff.png). Point to the teal bars first and then the orange bars.

**Say** — “Teal shows false rejections among people with no recorded difficulty. For every hundred such applicants under 30, about 45 were flagged. Among those aged 45 to 59, about 22 were flagged. Orange answers a different question. Among people who did experience difficulty, how many slipped through? For the oldest group, the model missed more than half. Applicants and lenders have reasons to care about different errors.”

## 4 · A smaller gender gap can hide an increase in errors  |  2:00–3:05

**On screen** — [Gender comparison chart](gender_comparison.png). Highlight “M minus F: 13.25 → 8.94 percentage points.” Keep the chart's threshold note visible.

**Say** — “We retrained the model after removing 44 inputs, including recorded gender and statistics computed using gender. We kept the same data splits and let each model choose its cutoff using the same validation rule. The gender gap shrank by about four percentage points. Look at the two female bars. The false rejection rate rose from 23 to over 27 percent. The male rate stayed around 36 percent. Overall, fewer people were approved. We also tried holding the number of validation rejections fixed. The gap still narrowed, but this time the male error rate fell. Which group benefits depends on how the cutoff is set.”

## 5 · What if an external score disappears?  |  3:05–3:55

**On screen** — [Missing-score chart](missing_score.png). Show the first split as a concrete example, “1,643 of 18,996 eligible applications switched to rejection.”

**Say** — “We took applicants who initially qualified, had an external score on file, and showed no recorded repayment difficulty. We hid that score, recalculated the features that depended on it, and scored each application again. We kept the model and cutoff fixed. Across five splits, nearly nine percent switched to rejection. For applicants under 30, that rose to about twelve percent. This tells us how the model responds to losing information. We do not know why a score might be missing in practice.”

## 6 · How should this score be used?  |  3:55–4:40

**On screen** — “Avoid automatic denial. Evaluate human review.” Add “10% reviewed → 38.34% of recorded difficulties captured.” Include the source credits below in the slide footer or a reference slide.

**Say** — “We would avoid automatic denials based on this score alone. The errors vary sharply across groups, and the same application can cross the threshold when one input disappears. One use worth testing is prioritizing human review. The highest-risk ten percent contained about 38 percent of recorded difficulties. Most difficulties still fell outside that list. Before deployment, we would test on more recent applicants, check external-score coverage, and measure how human review affects errors and access to credit.”

### Credits for the deck

- Home Credit Group (2018). [Home Credit Default Risk, competition data and field descriptions](https://www.kaggle.com/competitions/home-credit-default-risk/data).
- James Dellinger (2018). [Home Credit: Putting All the Steps Together, v10](https://www.kaggle.com/code/jamesdellinger/home-credit-putting-all-the-steps-together/10).
- Figures and results from our five-split audit. See [Methods and Q&A](Methods.md) for the experimental design, verification and AI-use statement.
