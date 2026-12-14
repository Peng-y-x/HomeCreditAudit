# Who gets flagged for repayment risk?

**A fairness audit of James Dellinger's Home Credit LightGBM model**

[Run the analysis in Colab](https://colab.research.google.com/github/Peng-y-x/HomeCreditAudit/blob/main/Home_Credit_Audit.ipynb) · [View the executed notebook](Home_Credit_Audit.ipynb) · [Rebuild from raw data](Reproduce.md) · [Presentation guide](Presentation.md)

## Follow the experiment

| Stage | Implementation | Evidence |
|---|---|---|
| 1. Reproduce the published model | [Feature engineering and LightGBM](phase1_baseline.ipynb) · [Runner](run_phase1.py) · [Rank comparison](compare_author_predictions.py) | [Baseline run](baseline_run.json) · [Agreement with the author](rank_comparison.json) |
| 2. Profile the inputs | [Executed profiling notebook](phase2_profile.ipynb) | Eight source tables, 1,275 model inputs, missingness, group counts and score distributions |
| 3. Fit four models on five splits | [Preprocessing](prepare.py) · [Training, thresholding, masking and TreeSHAP](train.py) | [20 fit settings](split_settings.csv) · [44 removed features](gender_features.csv) |
| 4. Evaluate the held-out results | [Fairlearn, calibration and bootstrap](analyze.py) · [Independent checks](verify.py) | [Verification record](verification.json) · [Sensitivity curves](sensitivity_pp.csv) |
| 5. Rebuild the presentation | [Executed audit notebook](Home_Credit_Audit.ipynb) · [Chart code](slide_charts.py) | Counts, recomputed rates and three slide graphics below |

The two review notebooks run from aggregate results. The full training workflow uses the official competition files, which you can download through Kaggle. See the [run instructions](Reproduce.md) for the exact order and data dependencies.

## Main finding

Among applicants with no recorded repayment difficulty, our simulated policy rejected **36.26% of the male group and 23.01% of the female group**. Removing gender-related inputs narrowed the gap. The female group's false rejection rate rose to 27.45%, while the male group's rate stayed close to 36%.

Start with the [five-minute slide outline and speaker notes](Presentation.md). Each chart below is a high-resolution PNG. Open the image and download the original to insert it into PowerPoint. The [methods and Q&A](Methods.md) explain the denominators, validation rules, robustness checks and sources.

## Which errors did each age group face?

Among applicants under 30 with no recorded difficulty, 44.53% would have been rejected. Among applicants aged 60 or older who did experience difficulty, the model missed 53.54%. The denominators differ because these are different kinds of errors.

![False rejection decreases across age bands while missed repayment difficulty increases.](age_tradeoff.png)

## What changed after removing gender inputs?

The gap fell from **13.25 to 8.94 percentage points** when each model selected its own threshold by the same validation rule. At matched validation rejection volumes, the gap fell to **8.47 points** and the male group's rate fell to 33.07%. The threshold policy affects who benefits.

![False rejection rates before and after dropping 44 gender-related inputs.](gender_comparison.png)

## What if an external score becomes unavailable?

Of the initially approved applicants who had an observed external score and no recorded difficulty, **8.70%** switched to simulated rejection after we withheld that score. We rescored the same applications with the fitted model and threshold fixed.

![The share that switched to rejection was 12.19% under age 30 and 5.30% at age 60 or above.](missing_score.png)

## Numbers behind the slides

| File | What to use it for |
|---|---|
| [Group metrics](group_metrics.csv) | Per-split counts, approval rates, FPR, FNR, AUC and Brier scores |
| [Split settings](split_settings.csv) | Training, validation and test sizes, thresholds and model variants |
| [Bootstrap intervals](bootstrap_pp.csv) | First-split uncertainty, in percentage points |
| [Matched volume](matched_volume.csv) | Gender-specific error rates under a comparable rejection budget |
| [Masking experiment](masking.csv) | Exact counts of eligible applications and changes in decision |
| [Review capacity](review_capacity.csv) | Precision, recall and lift for the highest-risk 10% |

Rates in the CSVs are proportions. Fields ending in `_pp` and the interval estimates in `bootstrap_pp.csv` use percentage points. The charts report equal-weight means across five held-out splits. Calculate differences before rounding. All lending decisions here are simulations. The competition provides repayment outcomes for the labeled sample and does not reveal actual decisions under our rule.

**Data and model credits.** Home Credit Group, [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data), 2018. James Dellinger, [Home Credit: Putting All the Steps Together, v10](https://www.kaggle.com/code/jamesdellinger/home-credit-putting-all-the-steps-together/10), [source snapshot](https://github.com/jamesdellinger/kaggle_home_credit_default_risk_competition/tree/8276951ca95a5a0f0060bbbab2c6737c13fbc8e1). The charts and tables summarize our audit runs.
