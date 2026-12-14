"""Check a complete local run against the official inputs and write an English results record."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    root = Path(__file__).resolve().parent
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if info["status"] != "complete":
        parser.error(f"Run status is {info['status']}; completed test predictions are required.")
    manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf-8"))
    data = Path(info["data_dir"])
    labels = pd.read_csv(data / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"]).set_index("SK_ID_CURR")
    test_ids = pd.read_csv(data / "sample_submission.csv", usecols=["SK_ID_CURR"]).SK_ID_CURR
    assert labels.index.is_unique and test_ids.is_unique
    folds = []
    rows = []
    for fold in range(1, 6):
        df = pd.read_csv(run / f"validation_fold_{fold}.csv", float_precision="round_trip").set_index("SK_ID_CURR")
        assert df.fold.eq(fold).all() and df.score.between(0, 1).all()
        assert df.TARGET.equals(labels.loc[df.index, "TARGET"])
        score = roc_auc_score(df.TARGET, df.score)
        folds.append(df)
        rows.append((fold, len(df), int(df.TARGET.sum()), score))
    oof = pd.concat(folds)
    assert oof.index.is_unique and oof.index.sort_values().equals(labels.index.sort_values())
    fold_scores = [row[3] for row in rows]
    mean_auc = np.mean(fold_scores)
    pooled_auc = roc_auc_score(oof.TARGET, oof.score)
    np.testing.assert_allclose(fold_scores, info["fold_auc"], atol=1e-10, rtol=0)
    np.testing.assert_allclose([mean_auc, pooled_auc], [info["mean_fold_auc"], info["pooled_oof_auc"]], atol=1e-10, rtol=0)
    preds = pd.read_csv(run / "kaggle_home_credit_submission_final.csv", float_precision="round_trip")
    assert preds.SK_ID_CURR.equals(test_ids) and preds.TARGET.between(0, 1).all()
    scores = {}
    for seed in info["training_seeds"]:
        frame = pd.read_csv(run / f"test_seed_{seed}.csv", float_precision="round_trip")
        assert frame.SK_ID_CURR.equals(test_ids) and frame.score.between(0, 1).all()
        scores[seed] = frame.score
    assert list(scores) == [42, 10, 2018, 38, 28] and info["final_boost_rounds"] == 8615
    ranks = pd.DataFrame(scores).rank(method="average").mean(axis=1)
    blend = (ranks - ranks.min()) / (ranks.max() - ranks.min())
    np.testing.assert_allclose(preds.TARGET, blend, atol=1e-12, rtol=0)
    assert (len(labels), len(test_ids)) == (info["train_rows"], info["test_rows"])
    feature_count = len(pd.read_csv(run / "feature_names.csv"))
    assert feature_count == info["features"]
    lines = [
        "# Phase 1 results · Home Credit Default Risk",
        "",
        f"The full run used {len(labels):,} labeled applicants ({int(labels.TARGET.sum()):,} positive outcomes), "
        f"{len(test_ids):,} competition test applicants, and {feature_count:,} engineered features. "
        f"The mean validation ROC–AUC was **{mean_auc:.6f}**. Pooling the out-of-fold scores gave **{pooled_auc:.6f}**.",
        "",
        "## Held-out validation",
        "",
        "Each labeled applicant received one held-out prediction. The five folds were stratified without shuffling. "
        "Each fold used its training labels for target encoding, seed 8, and validation AUC for early stopping. "
        "The validation fold also selects the boosting iteration. Global unsupervised feature engineering follows the published pipeline.",
        "",
        "| Fold | Applicants | Positive outcomes | ROC–AUC |",
        "|---|---:|---:|---:|",
        *[f"| {f} | {n:,} | {pos:,} | {auc:.6f} |" for f, n, pos, auc in rows],
        "",
        "## Competition predictions",
        "",
        f"Five models trained on all {len(labels):,} labeled applicants with 8,615 rounds each. "
        "Seeds were 42, 10, 2018, 38, and 28. All prediction IDs matched the official submission template in order. "
        "Recomputing the average-rank blend from the five score files reproduced the final submission to absolute tolerance 1e-12. "
        "The blend is a relative risk score. Competition test labels are unavailable, so an independent test AUC cannot be calculated here.",
        "",
        "## Reproducibility",
        "",
        f"- Code revision: `{info['commit']}`.",
        f"- Official archive SHA-256: `{manifest['archive_sha256']}`.",
        f"- Run started at `{info['started_utc']}` and finished at `{info['finished_utc']}` (UTC).",
        f"- Python: `{info['python'].split()[0]}`. Libraries: " + ", ".join(f"{k} {v}" for k, v in info["packages"].items()) + ".",
        "- The README documents compatibility adjustments and references the original source. "
        "The executed notebook, per-fold scores, per-seed scores, fold assignments, feature names, and run metadata are in this directory.",
    ]
    (run / "phase1_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:3]))


if __name__ == "__main__":
    main()
