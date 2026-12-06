"""Reproduce Table 4's sparse-model row and the grouped sensitivity check."""
import argparse
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

UCI_CSV = "https://archive.ics.uci.edu/static/public/891/data.csv"
SEED = 42
CONFIGURATIONS = {
    "Full elastic net": (0.1, 0.1),
    "Sparse elastic net": (0.003, 0.9),
    "Unregularized": (None, None),
}


def fit_and_score(features, labels, train, test, split_name):
    scale_columns = features.columns[features.nunique() > 2].tolist()
    ordered_columns = scale_columns + [col for col in features if col not in scale_columns]
    results = []
    for name, (c, mix) in CONFIGURATIONS.items():
        options = dict(class_weight="balanced", max_iter=2000, random_state=SEED)
        if c is None:
            options.update(solver="lbfgs", C=np.inf)
        else:
            options.update(solver="saga", tol=0.001, C=c, l1_ratio=mix)

        scaler = ColumnTransformer(
            [("scale", StandardScaler(), scale_columns)], remainder="passthrough"
        )
        model = make_pipeline(scaler, LogisticRegression(**options))
        model.fit(features.iloc[train], labels.iloc[train])
        scores = model.predict_proba(features.iloc[test])[:, 1]
        predicted = scores >= 0.5
        actual = labels.iloc[test]
        coefficients = model[-1].coef_[0]
        results.append({
            "split": split_name,
            "model": name,
            "precision": precision_score(actual, predicted),
            "recall": recall_score(actual, predicted),
            "f1": f1_score(actual, predicted),
            "roc_auc": roc_auc_score(actual, scores),
            "average_precision": average_precision_score(actual, scores),
            "nonzero_predictors": np.count_nonzero(coefficients),
            "dropped_predictors": ", ".join(
                col for col, coefficient in zip(ordered_columns, coefficients) if coefficient == 0
            ),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=UCI_CSV, help="UCI dataset 891 CSV path or URL")
    parser.add_argument("--output", type=Path, default=Path("supplementary_results.csv"))
    args = parser.parse_args()

    if args.data.startswith(("https://", "http://")):
        with urlopen(args.data, timeout=30) as response:
            data = pd.read_csv(response)
    else:
        data = pd.read_csv(args.data)
    labels = data["Diabetes_binary"]
    features = data.drop(columns=["ID", "Diabetes_binary"])
    if features.shape != (253_680, 21) or labels.value_counts().to_dict() != {0: 218_334, 1: 35_346}:
        raise ValueError("Use the original UCI dataset 891 CSV, in its published row order.")

    groups = pd.util.hash_pandas_object(features, index=False).to_numpy()
    if len(np.unique(groups)) != len(features.drop_duplicates()):
        raise RuntimeError("Distinct predictor patterns received the same group identifier.")

    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=SEED
    )
    group_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    group_train, group_test = next(group_splitter.split(features, labels, groups))

    results = []
    for name, train_rows, test_rows in [
        ("Original", train, test),
        ("Grouped", group_train, group_test),
    ]:
        overlap = np.isin(groups[test_rows], np.unique(groups[train_rows]))
        if name == "Grouped" and overlap.any():
            raise RuntimeError("An identical predictor pattern crossed the grouped split.")
        print(
            f"{name}: {len(train_rows):,} training rows, {len(test_rows):,} test rows, "
            f"{labels.iloc[test_rows].sum():,} test positives, and {overlap.sum():,} "
            "test rows with a predictor pattern also seen in training.",
            flush=True,
        )
        results.extend(fit_and_score(features, labels, train_rows, test_rows, name))

    report = pd.DataFrame(results)
    print(report.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    report.to_csv(args.output, index=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
