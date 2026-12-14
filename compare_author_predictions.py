"""Compare Dellinger's published Kaggle v10 output to the verified local submission."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def load_scores(path, name):
    expected = "kaggle_home_credit_submission_final.csv"
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            names = [n for n in archive.namelist() if Path(n).name == expected]
            if len(names) != 1:
                raise ValueError(f"Expected exactly one {expected} in {path}")
            with archive.open(names[0]) as stream:
                table = pd.read_csv(stream, dtype={"TARGET": str})
    else:
        table = pd.read_csv(path, dtype={"TARGET": str})
    if list(table.columns) != ["SK_ID_CURR", "TARGET"]:
        raise ValueError(f"Unexpected columns in {path}")
    scores = table.set_index("SK_ID_CURR", verify_integrity=True).TARGET.map(float).rename(name)
    if scores.index.hasnans or not scores.between(0, 1).all():
        raise ValueError(f"Missing ID or invalid score in {path}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author", type=Path)
    parser.add_argument("--run", type=Path, help="Completed baseline run folder")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    submission = "kaggle_home_credit_submission_final.csv"
    completed = sorted((root / "runs").glob("*/" + submission))
    if not args.run and not completed:
        parser.error("Run baseline training first or provide --run.")
    local_path = args.run / submission if args.run else completed[-1]
    ours = load_scores(local_path, "local_score")
    author = load_scores(args.author, "author_score")
    if len(ours) != 48744 or not ours.index.sort_values().equals(author.index.sort_values()):
        raise ValueError(f"ID mismatch: local-only {len(ours.index.difference(author.index))}, "
                         f"author-only {len(author.index.difference(ours.index))}")
    data = pd.concat([author, ours.reindex(author.index)], axis=1)
    data["local_minus_author"] = data.local_score - data.author_score
    data["absolute_difference"] = data.local_minus_author.abs()
    for source in ("author", "local"):
        data[source + "_rank"] = data[source + "_score"].rank(ascending=False, method="average")
    data["rank_change"] = data.local_rank - data.author_rank
    data["absolute_rank_change"] = data.rank_change.abs()
    data = data.sort_values("absolute_difference", ascending=False, kind="stable")
    abs_diff = data.absolute_difference
    summary = {
        "source": "https://www.kaggle.com/code/jamesdellinger/home-credit-putting-all-the-steps-together/output",
        "author_file": args.author.name,
        "author_file_sha256": hashlib.sha256(args.author.read_bytes()).hexdigest(),
        "local_file_sha256": hashlib.sha256(local_path.read_bytes()).hexdigest(),
        "matched_ids": len(data), "same_input_order": author.index.equals(ours.index),
        "exact_numeric_matches": int((abs_diff == 0).sum()),
        "different_over_1e-12": int((abs_diff > 1e-12).sum()),
        "higher_by_over_1e-12": int((data.local_minus_author > 1e-12).sum()),
        "lower_by_over_1e-12": int((data.local_minus_author < -1e-12).sum()),
        "mean_absolute_difference": float(abs_diff.mean()),
        "median_absolute_difference": float(abs_diff.median()),
        "maximum_absolute_difference": float(abs_diff.max()),
        "absolute_difference_over_0.01": int((abs_diff > 0.01).sum()),
        "spearman": float(data.local_rank.corr(data.author_rank)),
        "maximum_absolute_rank_change": float(data.absolute_rank_change.max()),
    }
    dest = root / "author_comparison"
    dest.mkdir(exist_ok=True)
    data.to_csv(dest / "all_predictions_compared.csv")
    data.loc[abs_diff > 1e-12].to_csv(dest / "prediction_differences.csv")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))
    print(data.head(5).to_string())
    print(data.nlargest(3, "absolute_rank_change").to_string())


if __name__ == "__main__":
    main()
