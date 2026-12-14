# Reproducing the Home Credit audit

## Run the analysis without a Kaggle download

Open [Home_Credit_Audit.ipynb in Colab](https://colab.research.google.com/github/Peng-y-x/HomeCreditAudit/blob/main/Home_Credit_Audit.ipynb) and choose **Runtime → Run all**. It uses NumPy, pandas, Matplotlib and IPython. The notebook reads aggregate CSVs from the repository when you open it in a fresh Colab session. A local checkout uses its own copies. The outputs include all three presentation charts and the threshold sensitivity curves.

The notebook recomputes FPR, FNR, approval, group gaps, masking transitions, binned calibration error, precision, recall and lift from aggregate counts. It verifies the first-split bootstrap point estimates and the selected thresholds against the saved curves. Individual scores are required to re-estimate ROC–AUC, choose thresholds and resample applications. The full workflow below handles those calculations.

The [profiling notebook](phase2_profile.ipynb) has its own embedded aggregate summaries and the code that produced them. Run it with the configuration field empty for the quick review. To recreate only the three slide images from a checkout, run `python slide_charts.py`. It writes PNGs to `figures/`.

## Refit from the original data

Use a high-memory machine. The Phase 1 feature checkpoint alone is about 3.55 GB. Run commands from the root of this repository in a fresh Python environment. The original local run used Python 3.14.7, LightGBM 4.6.0 and Fairlearn 0.13.0. [Baseline versions](baseline_run.json) and [audit versions](verification.json) record the rest of the tested environment. The dependency ranges allow compatible environments. Numerical differences can occur across versions.

### 1. Build applicant-level inputs

Download the [official competition archive](https://www.kaggle.com/competitions/home-credit-default-risk/data) as `home-credit-default-risk.zip` in the repository root, or place the extracted files in `data/`. The [input manifest](data_manifest.json) records file sizes, row counts and the archive checksum. The preflight cell lists the eight model tables. Include the dictionary for profiling and the sample submission for the reproduction checks.

```bash
python -m pip install -r requirements.txt
python run_phase1.py --preprocess
```

The runner executes the preprocessing cells in [phase1_baseline.ipynb](phase1_baseline.ipynb). It links loan histories to application IDs, handles sentinel values, aggregates prior records, and checks alignment before writing `runs/<timestamp>/features.pkl`. Keep the cell order intact because the runner and the audit preprocessing reuse the notebook's feature definitions. Only load checkpoints you created locally.

### 2. Reproduce the original ranking and inspect the inputs

This step reproduces the competition workflow. The controlled audit in step 3 can start directly after step 1. Replace `RUN_FOLDER` below with the checkpoint directory printed in step 1.

```bash
python run_phase1.py --train-from RUN_FOLDER
python verify_phase1.py RUN_FOLDER
python compare_author_predictions.py reference/kaggle_home_credit_submission_final.csv --run RUN_FOLDER
```

For the comparison command, download the [published v10 output](https://www.kaggle.com/code/jamesdellinger/home-credit-putting-all-the-steps-together/output) into `reference/` first. The script aligns application IDs, recomputes ranks, and writes local comparisons under `author_comparison/`. For full profiling, set the first configuration field in [phase2_profile.ipynb](phase2_profile.ipynb) to this checkout's absolute path. The optional cells read the completed baseline run and the author's reference file. The final cells check the rebuilt results against the original run and may flag differences across environments.

The baseline port replaces obsolete pandas operations, handles sentinel dates explicitly, makes LightGBM feature names safe and enables the published serial validation path. Five validation fits produced a pooled out-of-fold AUC of 0.79599. Five full-data fits produced the final averaged rank score. The [original v10 source](https://github.com/jamesdellinger/kaggle_home_credit_default_risk_competition/tree/8276951ca95a5a0f0060bbbab2c6737c13fbc8e1) is credited in the notebook.

### 3. Run the five-split audit

```bash
python prepare.py
python train.py
python analyze.py
python verify.py
```

| Script | What happens | Local output |
|---|---|---|
| [prepare.py](prepare.py) | Make disjoint 60/20/20 partitions, inspect history vocabularies, mask zero divisors before aggregating histories | Split membership, codebook checks and cached ratio features |
| [train.py](train.py) | Compare the published-style control, cross-fitted model, safe-ratio model and gender removal. Select validation thresholds. Rescore the masked test cases and compute near-boundary TreeSHAP values. | 20 models, validation and test scores, thresholds and traces |
| [analyze.py](analyze.py) | Check Fairlearn rates against confusion counts. Compute capacity, sensitivity, calibration, bootstrap intervals and matched-volume comparisons. | Tables under `results/` and plots under `figures/` |
| [verify.py](verify.py) | Reconstruct a score from linked records, check the removed inputs against every tree ensemble, verify TreeSHAP additivity and measure split overlap | Verification, local applicant trace and calibration summary |

Training resumes at completed fits. Use `python train.py --refit` after changing data, model settings or preprocessing. Run all five seeds before analysis and verification. The audit uses the latest available Phase 1 feature checkpoint. Keep one dataset version per checkout.

### 4. Match an output to a slide

The root CSVs are the saved results used for the presentation. Fresh runs write to `results/` so the reference tables stay available for comparison.

| Slide | Calculations in the code | Saved evidence |
|---|---|---|
| 2. Risk model | `split`, `threshold`, `metric_rows` | [Split settings](split_settings.csv), [group metrics](group_metrics.csv) |
| 3. Age | `rates`, `gaps`, `boot`, `sensitivity` | [Bootstrap](bootstrap_pp.csv), [threshold grid](sensitivity_pp.csv), [test overlaps](test_overlap.csv) |
| 4. Gender | Feature removal in `train.run`, followed by `matched_volume` | [Removed features](gender_features.csv), [comparison at matched volume](matched_volume.csv) |
| 5. Missing score | `mask_external` and `masking` | [Eligible and crossing counts](masking.csv) |
| 6. Review policy | `review` and `calibration` | [Top-decile results](review_capacity.csv), [reliability bins](calibration_bins.csv) |

In `sensitivity_pp.csv`, FPR, FNR and approval are signed gaps in percentage points. In `group_metrics.csv` those fields are rates on a zero-to-one scale. Compare unrounded split values, then round for the slides. The test sets overlap, so pooling them would count some applications repeatedly.

The public release includes code, aggregate outputs and execution records. Raw tables, per-application predictions, feature checkpoints, individual explanations and fitted models are generated locally. See [Methods.md](Methods.md) for the limitations and AI-use disclosure.
