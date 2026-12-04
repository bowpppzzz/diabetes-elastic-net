"""
Part 2 of the extra analyses (run AFTER extra_analyses_colab.py, in a Colab cell or as a script).
1) Tunes gradient boosting on the TRAINING set only (3-fold CV), so the boosting model is no longer untuned.
2) Runs paired bootstrap tests of gradient boosting minus elastic net (ROC-AUC, PR-AUC, F1).
3) Saves the test-set predictions to test_predictions.csv, which is used to draw the precision-recall curve.
Same split and settings as the paper: seed 42, stratified 80/20, elastic net C=0.1, l1_ratio=0.1, saga, balanced weights.
Expected runtime: about 5 to 15 minutes on Colab.
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

DATA_PATH = "diabetes_binary_health_indicators_BRFSS2015.csv"
if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".csv"):
    DATA_PATH = sys.argv[1]
SEED, N_BOOT, TARGET = 42, 1000, "Diabetes_binary"
SCALE = ["BMI", "Age", "GenHlth", "MentHlth", "PhysHlth", "Education", "Income"]

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    print(f"{DATA_PATH} not found; downloading UCI dataset 891 instead.")
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ucimlrepo"])
        from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=891)
    df = pd.concat([ds.data.targets, ds.data.features], axis=1)
    df[TARGET] = df[TARGET].astype(int)
print(df.shape, "positive rate:", round(df[TARGET].mean(), 4))  # expect (253680, 22) and 0.1393

X, y = df.drop(columns=TARGET), df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

def make(model):
    pre = ColumnTransformer([("s", StandardScaler(), SCALE)], remainder="passthrough")
    return Pipeline([("pre", pre), ("m", model)])

enet = make(LogisticRegression(penalty="elasticnet", solver="saga", C=0.1, l1_ratio=0.1,
                               class_weight="balanced", max_iter=2000, random_state=SEED))
nopen = make(LogisticRegression(penalty=None, solver="saga", class_weight="balanced",
                                max_iter=2000, random_state=SEED))
gb = make(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED))

# ---- tune gradient boosting on the training set only ----
grid = {"m__learning_rate": [0.05, 0.1], "m__max_leaf_nodes": [15, 31, 63], "m__l2_regularization": [0.0, 1.0]}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
t0 = time.time()
search = GridSearchCV(make(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
                      grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
search.fit(Xtr, ytr)
print(f"\nGB tuning: {len(search.cv_results_['params'])} settings x 3 folds, {time.time()-t0:.0f}s")
print("Best parameters:", search.best_params_)
print("Best mean CV ROC-AUC:", round(search.best_score_, 4))
gb_tuned = search.best_estimator_

preds = {}
for name, m in [("Elastic net", enet), ("No penalty", nopen), ("GB default", gb), ("GB tuned", gb_tuned)]:
    if name != "GB tuned":
        m.fit(Xtr, ytr)
    preds[name] = m.predict_proba(Xte)[:, 1]

def metrics(yt, p):
    yh = (p >= 0.5).astype(int)
    return np.array([precision_score(yt, yh, zero_division=0), recall_score(yt, yh), f1_score(yt, yh),
                     roc_auc_score(yt, p), average_precision_score(yt, p)])
NAMES = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
yt = yte.values
print("\n-- Test results at threshold 0.5 --")
print(pd.DataFrame({k: metrics(yt, p) for k, p in preds.items()}, index=NAMES).T.round(4).to_string())

# ---- paired bootstrap: same resample for every model ----
rng = np.random.default_rng(SEED)
store = {k: [] for k in preds}
for _ in range(N_BOOT):
    i = rng.integers(0, len(yt), len(yt))
    for k, p in preds.items():
        store[k].append(metrics(yt[i], p[i]))
store = {k: np.array(v) for k, v in store.items()}
print(f"\n-- 95% bootstrap CIs ({N_BOOT} resamples) --")
for k, v in store.items():
    print(k, {n: (round(float(np.percentile(v[:, j], 2.5)), 3), round(float(np.percentile(v[:, j], 97.5)), 3))
              for j, n in enumerate(NAMES)})
print("\n-- Paired differences vs elastic net (mean, 95% CI) --")
for k in ["GB default", "GB tuned", "No penalty"]:
    d = store[k] - store["Elastic net"]
    print(k, "minus Elastic net:")
    for j, n in enumerate(NAMES):
        print(f"   {n:9s} {d[:, j].mean():+.4f}  ({np.percentile(d[:, j], 2.5):+.4f}, {np.percentile(d[:, j], 97.5):+.4f})")

out = pd.DataFrame({"y_true": yt, "p_enet": preds["Elastic net"], "p_nopen": preds["No penalty"],
                    "p_gb": preds["GB default"], "p_gb_tuned": preds["GB tuned"]})
out.to_csv("test_predictions.csv", index=False)
print("\nSaved test_predictions.csv:", out.shape)
try:
    from google.colab import files
    files.download("test_predictions.csv")
except Exception:
    print("Not in Colab: find test_predictions.csv next to this script.")
