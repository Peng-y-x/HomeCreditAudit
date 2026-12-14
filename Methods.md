# Methods and questions for the presentation

## What did the model predict?

Home Credit defines `TARGET=1` as a payment more than an undisclosed number of days late on at least one of the first several installments. A zero label means the dataset recorded no such event within that window. It cannot establish lifetime repayment behavior. The labeled file has 24,825 positives among 307,511 applications (8.07%). We used the 48,744 unlabeled competition applications only for input profiling and reproduction comparisons, with pooled covariates also present in the published-style preprocessing control.

The original workflow combines application characteristics, bureau accounts and monthly history, previous applications, cash-loan records, installment payments and card balances. It aggregates histories by application, constructs ratios and group summaries, target-encodes categorical features and trains boosted trees. The competition submission averages prediction ranks across five fits and rescales them. We used single-fit scores before rank blending for probability calibration and threshold decisions.

## Which AUC belongs on the slides?

Use **0.7933** for the primary held-out audit. The separate Phase 1 reproduction yielded **0.79599** pooled out-of-fold AUC. We reproduced the author's ranking closely, with Spearman correlation 0.99533 across the competition sample and 95.12% overlap in the highest-risk decile. That overlap measures agreement between two rankings. The 38.34% recall figure measures how many observed positive cases the review list captured on labeled test data.

| Audit variant in the CSVs | Change from the preceding row | AUC | M minus F, FPR gap |
|---|---|---:|---:|
| `published_style` | Original-style pooled reference statistics and own-label training encodings under the audit training budget | 0.7928 | 13.75 pp |
| `crossfit` | Training-only reference statistics and category mappings, plus five inner folds for target encoding | 0.7932 | 13.13 pp |
| `safe_ratios` | Mask zero divisors before aggregating histories and remove residual infinities. This is the primary model | 0.7933 | 13.25 pp |
| `no_gender` | Remove 44 direct and gender-derived inputs, leaving 1,231 model features | 0.7918 | 8.94 pp |

Each audit variant used LightGBM with 500 trees and a learning rate of 0.06. The original full-data reproduction used 8,615 rounds per final fit. Differences in training budget, validation design and preprocessing rule out attributing the entire AUC change to one factor.

## How were thresholds chosen?

We repeated stratified splits with seeds 11, 23, 37, 51 and 71. Each split had 184,506 training, 61,502 validation and 61,503 test applications. The test set contained 56,538 negatives and 4,965 positives. Within a split the three sets were disjoint. The primary model's validation cutoffs ranged from 0.07575 to 0.08316.

Each model maximized balanced accuracy, the average of the recalls for the two classes, on validation data. Ties went to the highest cutoff. A score at or above it triggered a simulated rejection. The rule assigns equal weight to both classes even though recorded difficulties are relatively rare. A lender's actual costs could motivate a different rule.

## How do we read the rates?

| Metric | Denominator and event | Who bears the cost? |
|---|---|---|
| FPR | Among recorded negatives, the fraction flagged | Applicants who would lose access despite no recorded difficulty |
| FNR | Among recorded positives, the fraction approved | Lenders who miss repayment risk |
| Approval | Among all group members, the fraction below the cutoff | Applicants seeking access |
| ROC–AUC | Probability a random positive outranks a random negative, with half credit for ties | Users who need a risk ranking |

The primary model averaged 69.02% approval, 27.42% FPR and 28.46% FNR. Age in years equals the negative of `DAYS_BIRTH` divided by 365.25. Bands start at ages 30, 45 and 60, inclusive. Recorded gender uses F and M. Four XNA records remain in the overall results and are excluded from subgroup comparisons because none has a positive outcome. Fairlearn MetricFrame rates were checked against confusion counts.

## How stable were the gaps?

The primary M−F FPR gap ranged from 12.58 to 13.74 percentage points across splits. For applicants under 30 versus ages 45–59 it averaged 22.54 points. Both differences stayed positive on the sampled threshold grid between the 5th and 95th validation score percentiles.

| First test split only | Observed gap | 95% bootstrap interval |
|---|---:|---:|
| Male minus female FPR | 13.18 pp | 12.38 to 13.97 pp |
| Under 30 minus ages 45–59 FPR | 21.71 pp | 20.44 to 22.91 pp |

We resampled applications 1,000 times with the first model and threshold fixed. These intervals describe test-sample uncertainty conditional on that fit. Pairs of test sets shared 12,210 to 12,365 applications. Report the five-split range separately from the bootstrap interval.

## Does removing gender help everyone?

| Policy | Female FPR | Male FPR | Gap | Overall approval |
|---|---:|---:|---:|---:|
| Primary model | 23.01% | 36.26% | 13.25 pp | 69.02% |
| Gender inputs removed, balanced-accuracy cutoff | 27.45% | 36.38% | 8.94 pp | 66.03% |
| Gender inputs removed, matched validation rejection count | 24.60% | 33.07% | 8.47 pp | 69.03% |

In the additional matched-volume check, we chose the second model's threshold to match the primary model's rejection count on each validation set. We then froze both cutoffs for testing. The male FPR fell and the female FPR rose relative to the primary model. Other inputs can still carry information associated with gender. The audit measures disparities under specified rules and cannot identify causal discrimination.

## Did calibration or missing data matter?

Mean predicted risk was 7.99% against 8.07% observed. The average weighted absolute calibration error was about 0.33 percentage points using bins defined by validation deciles. Close calibration can coexist with different group error rates at one threshold.

The natural missing-score group had a 29.45% FPR, compared with 24.83% where the score was observed. The two groups can differ in other ways. Our paired stress test hid an available score, recomputed its dependent row features and kept training reference values fixed. The denominator counts initially approved negatives with an observed score. Across splits, 8.39% to 8.99% switched to rejection. On the first split, 1,643 / 18,996 = 8.65%. The five-split mean was 8.70%.

## What does review capacity tell us?

We ranked test applications by decreasing score and broke ties by ascending application ID. The first 6,150 applications per split had 30.96% precision, 38.34% recall and 3.83 times the base rate of difficulty. This estimates the yield of a review queue. Evaluating human reviewers would require records of their actions and outcomes.

## Sources and AI use

Data from [Home Credit Group](https://www.kaggle.com/competitions/home-credit-default-risk/data). Model code from [James Dellinger, version 10](https://www.kaggle.com/code/jamesdellinger/home-credit-putting-all-the-steps-together/10), [pinned source](https://github.com/jamesdellinger/kaggle_home_credit_default_risk_competition/tree/8276951ca95a5a0f0060bbbab2c6737c13fbc8e1). OpenAI Codex assisted with code adaptation, running and checking experiments, charts, and drafting these presentation materials. Validation included split-ID checks, independent confusion-count calculations, and replay of saved scores.
