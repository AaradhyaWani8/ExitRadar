import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from src.features import build_smotenc_prefix_steps, build_weighted_preprocessor

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

# Transparent business-cost assumptions (all figures in USD)
REPLACEMENT_COST_USD = 15000.0
ACTION_COST_USD = 1500.0
RETENTION_SUCCESS_RATE = 0.30
MAX_FLAGGED_RATE = 0.45
MIN_FLAGGED_RATE = 0.05

# ExitRadar chart palette
NAVY = "#1B2A4A"
CORAL = "#D95D39"
TEAL = "#2A9D8F"
AMBER = "#D99B26"
SLATE = "#475569"
MUTED = "#6B7280"
MODEL_COLORS = [NAVY, SLATE, TEAL, CORAL, AMBER]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DATA_DIR / "y_train.csv")[TARGET_COL].astype(int)
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv")[TARGET_COL].astype(int)

    assert X_train.isna().sum().sum() == 0, "X_train contains NaNs."
    assert X_test.isna().sum().sum() == 0, "X_test contains NaNs."
    assert set(y_train.unique()) == {0, 1}, "y_train must be binary {0, 1}."
    assert set(y_test.unique()) == {0, 1}, "y_test must be binary {0, 1}."
    return X_train, X_test, y_train, y_test


def compute_business_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float
) -> dict:
    assert np.isfinite(y_proba).all(), "Predicted probabilities contain NaN or Inf."
    assert (y_proba >= 0.0).all() and (y_proba <= 1.0).all(), (
        "Predicted probabilities must lie in [0, 1]."
    )

    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    n_total = len(y_true)
    flagged = int(tp + fp)
    flagged_rate = flagged / n_total

    net_value_per_tp = RETENTION_SUCCESS_RATE * REPLACEMENT_COST_USD - ACTION_COST_USD
    net_savings = float(tp * net_value_per_tp - fp * ACTION_COST_USD)
    baseline_loss = float((tp + fn) * REPLACEMENT_COST_USD)
    total_cost_with_model = baseline_loss - net_savings

    return {
        "threshold": round(float(threshold), 2),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged_count": flagged,
        "flagged_rate": float(flagged_rate),
        "net_savings_usd": round(net_savings, 2),
        "baseline_loss_usd": round(baseline_loss, 2),
        "total_cost_with_model_usd": round(total_cost_with_model, 2),
    }


def optimize_threshold_oof(
    y_train: np.ndarray, oof_proba: np.ndarray
) -> tuple[float, pd.DataFrame]:
    thresholds = np.round(np.arange(0.05, 0.901, 0.01), 2)
    curve_rows = [
        compute_business_metrics(y_train, oof_proba, float(t)) for t in thresholds
    ]
    curve_df = pd.DataFrame(curve_rows)

    feasible = curve_df[
        (curve_df["flagged_rate"] >= MIN_FLAGGED_RATE)
        & (curve_df["flagged_rate"] <= MAX_FLAGGED_RATE)
    ]
    search_df = feasible if len(feasible) > 0 else curve_df

    best_idx = search_df["net_savings_usd"].idxmax()
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def build_candidate_specs(pos_weight: float) -> list[dict]:
    specs = []

    # 1. Baseline Logistic Regression (class-weighted)
    lr_weighted_pipe = Pipeline(
        steps=build_weighted_preprocessor().steps
        + [
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )
    specs.append(
        {
            "name": "LogReg (Weighted)",
            "pipeline": lr_weighted_pipe,
            "search_type": "grid",
            "param_grid": {
                "model__penalty": ["l1", "l2"],
                "model__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
            },
        }
    )

    # 2. Logistic Regression with SMOTENC inside CV folds
    lr_smote_pipe = ImbPipeline(
        steps=build_smotenc_prefix_steps(random_state=RANDOM_STATE)
        + [
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            )
        ]
    )
    specs.append(
        {
            "name": "LogReg (SMOTENC)",
            "pipeline": lr_smote_pipe,
            "search_type": "grid",
            "param_grid": {
                "model__penalty": ["l1", "l2"],
                "model__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
            },
        }
    )

    # 3. Random Forest (tuned weighting & regularization)
    rf_pipe = Pipeline(
        steps=build_weighted_preprocessor().steps
        + [
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            )
        ]
    )
    specs.append(
        {
            "name": "Random Forest",
            "pipeline": rf_pipe,
            "search_type": "random",
            "n_iter": 24,
            "param_grid": {
                "model__n_estimators": [200, 350, 500],
                "model__max_depth": [4, 6, 8, 12, None],
                "model__min_samples_leaf": [2, 4, 8, 12],
                "model__max_features": ["sqrt", 0.3, 0.5],
                "model__class_weight": ["balanced", "balanced_subsample", None],
            },
        }
    )

    # 4. XGBoost (if installed)
    if HAS_XGB:
        xgb_pipe = Pipeline(
            steps=build_weighted_preprocessor().steps
            + [
                (
                    "model",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                )
            ]
        )
        specs.append(
            {
                "name": "XGBoost",
                "pipeline": xgb_pipe,
                "search_type": "random",
                "n_iter": 24,
                "param_grid": {
                    "model__n_estimators": [120, 200, 300],
                    "model__max_depth": [2, 3, 4, 5],
                    "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.6, 0.8, 1.0],
                    "model__min_child_weight": [1, 3, 6],
                    "model__reg_lambda": [1.0, 3.0, 8.0],
                    "model__scale_pos_weight": [
                        1.0,
                        round(pos_weight * 0.5, 2),
                        round(pos_weight, 2),
                    ],
                },
            }
        )

    # 5. LightGBM (if installed)
    if HAS_LGBM:
        lgbm_pipe = Pipeline(
            steps=build_weighted_preprocessor().steps
            + [
                (
                    "model",
                    LGBMClassifier(
                        objective="binary",
                        subsample_freq=1,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                        verbose=-1,
                    ),
                )
            ]
        )
        specs.append(
            {
                "name": "LightGBM",
                "pipeline": lgbm_pipe,
                "search_type": "random",
                "n_iter": 24,
                "param_grid": {
                    "model__n_estimators": [120, 200, 300],
                    "model__num_leaves": [7, 15, 31],
                    "model__max_depth": [3, 4, 6, -1],
                    "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.6, 0.8, 1.0],
                    "model__min_child_samples": [10, 20, 35],
                    "model__reg_lambda": [1.0, 3.0, 8.0],
                    "model__class_weight": ["balanced", None],
                },
            }
        )

    return specs


def to_serializable(obj):
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def plot_model_comparison_curves(
    y_test: np.ndarray, test_probas: dict[str, np.ndarray], winner_name: str
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    base_rate = float(y_test.mean())
    axes[0].axhline(
        base_rate,
        color=MUTED,
        linestyle="--",
        linewidth=1,
        label=f"No-skill baseline ({base_rate:.2f})",
    )
    axes[1].plot(
        [0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Random (0.50)"
    )

    for idx, (name, proba) in enumerate(test_probas.items()):
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        lw = 2.6 if name == winner_name else 1.5
        alpha = 1.0 if name == winner_name else 0.72

        prec, rec, _ = precision_recall_curve(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        axes[0].plot(
            rec, prec, color=color, linewidth=lw, alpha=alpha,
            label=f"{name} (PR-AUC={pr_auc:.3f})",
        )

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        axes[1].plot(
            fpr, tpr, color=color, linewidth=lw, alpha=alpha,
            label=f"{name} (ROC-AUC={roc_auc:.3f})",
        )

    axes[0].set_title("Held-Out Test Precision-Recall Curves", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Recall (Share of Leavers Caught)")
    axes[0].set_ylabel("Precision (Share of Flagged Who Leave)")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)

    axes[1].set_title("Held-Out Test ROC Curves", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    winner_pr = average_precision_score(y_test, test_probas[winner_name])
    winner_roc = roc_auc_score(y_test, test_probas[winner_name])
    takeaway = (
        f"Takeaway: {winner_name} leads model selection (Test PR-AUC={winner_pr:.3f}, "
        f"ROC-AUC={winner_roc:.3f}) vs. the {base_rate:.2f} attrition base rate."
    )
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "05_model_comparison_curves.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_threshold_business_cost(
    curve_df: pd.DataFrame, best_threshold: float, winner_name: str
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    best_row = curve_df.loc[curve_df["threshold"] == best_threshold].iloc[0]

    # Left panel: Net Expected Retention Value vs. Threshold
    axes[0].plot(
        curve_df["threshold"],
        curve_df["net_savings_usd"] / 1000.0,
        color=NAVY,
        linewidth=2.3,
        label="Net Expected Savings (OOF)",
    )
    axes[0].axhline(0, color=MUTED, linestyle="--", linewidth=1)
    axes[0].axvline(best_threshold, color=CORAL, linestyle="--", linewidth=1.6)
    axes[0].scatter(
        [best_threshold],
        [best_row["net_savings_usd"] / 1000.0],
        color=CORAL,
        s=70,
        zorder=5,
        label=f"Optimal t* = {best_threshold:.2f} (${best_row['net_savings_usd']:,.0f})",
    )
    axes[0].set_title(
        f"OOF Net Expected Value vs. Threshold ({winner_name})",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
    )
    axes[0].set_xlabel("Decision Threshold (Predicted Attrition Probability)")
    axes[0].set_ylabel("Net Expected Savings ($ Thousands, Train OOF)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)

    # Right panel: Recall, Precision, F1, and Flagged Workforce %
    axes[1].plot(curve_df["threshold"], curve_df["recall"], color=CORAL, linewidth=2.0, label="Recall")
    axes[1].plot(curve_df["threshold"], curve_df["precision"], color=TEAL, linewidth=2.0, label="Precision")
    axes[1].plot(curve_df["threshold"], curve_df["f1"], color=NAVY, linewidth=2.0, label="F1-Score")
    axes[1].plot(
        curve_df["threshold"],
        curve_df["flagged_rate"],
        color=AMBER,
        linestyle=":",
        linewidth=1.8,
        label="Flagged Workforce %",
    )
    axes[1].axvline(best_threshold, color=CORAL, linestyle="--", linewidth=1.5, label=f"t* = {best_threshold:.2f}")
    axes[1].set_title(
        "OOF Precision, Recall, F1 & Workload vs. Threshold",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
    )
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score / Proportion")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    takeaway = (
        f"Takeaway: Tuning strictly on OOF predictions sets t*={best_threshold:.2f}, balancing "
        f"Recall ({best_row['recall']:.1%}) and Precision ({best_row['precision']:.1%}) while flagging "
        f"{best_row['flagged_rate']:.1%} of staff."
    )
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "06_threshold_business_cost.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    default_metrics: dict, tuned_metrics: dict, winner_name: str
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0))

    panels = [
        (axes[0], default_metrics, f"Default Threshold (t = {default_metrics['threshold']:.2f})"),
        (axes[1], tuned_metrics, f"Business-Cost Threshold (t* = {tuned_metrics['threshold']:.2f})"),
    ]

    for ax, m, title in panels:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_totals = cm.sum(axis=1, keepdims=True)
        pct_matrix = np.divide(cm, row_totals, where=row_totals != 0) * 100.0

        ax.imshow(pct_matrix, cmap="Blues", vmin=0, vmax=100)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                pct = pct_matrix[r, c]
                text_color = "#FFFFFF" if pct > 55 else "#111827"
                ax.text(
                    c,
                    r,
                    f"{labels[r][c]}: {val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=text_color,
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted Stay", "Predicted Leave"])
        ax.set_yticklabels(["Actual Stay", "Actual Leave"])
        ax.set_title(
            f"{title}\nRecall={m['recall']:.2f} | Prec={m['precision']:.2f} | "
            f"F1={m['f1']:.2f} | Net=${m['net_savings_usd']:,.0f}",
            fontsize=10,
            fontweight="bold",
            color=NAVY,
        )

    takeaway = (
        f"Takeaway ({winner_name}, held-out test n=294): Business-cost threshold t*={tuned_metrics['threshold']:.2f} "
        f"catches {tuned_metrics['tp']}/{tuned_metrics['tp'] + tuned_metrics['fn']} leavers "
        f"with estimated net value ${tuned_metrics['net_savings_usd']:,.0f}."
    )
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "07_final_confusion_matrix.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=" * 76)
    print("PHASE 3: MODELING, THRESHOLD TUNING & EVALUATION")
    print("=" * 76)
    print(f"Library availability: XGBoost={HAS_XGB}, LightGBM={HAS_LGBM}")
    print(
        f"Business assumptions: Replace=${REPLACEMENT_COST_USD:,.0f}, "
        f"Action=${ACTION_COST_USD:,.0f}, RetentionSuccess={RETENTION_SUCCESS_RATE:.0%}"
    )

    X_train, X_test, y_train, y_test = load_splits()
    y_train_arr = y_train.values
    y_test_arr = y_test.values
    pos_weight = float((y_train_arr == 0).sum() / (y_train_arr == 1).sum())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    specs = build_candidate_specs(pos_weight=pos_weight)

    oof_rows = []
    test_rows = []
    fitted_models = {}
    oof_curves = {}
    test_probas = {}
    best_params_by_model = {}
    thresholds_by_model = {}

    for spec in specs:
        name = spec["name"]
        print(f"\nTuning {name} via 5-fold Stratified CV (scoring=average_precision)...")

        if spec["search_type"] == "grid":
            search = GridSearchCV(
                estimator=spec["pipeline"],
                param_grid=spec["param_grid"],
                scoring="average_precision",
                cv=cv,
                n_jobs=1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=spec["pipeline"],
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                scoring="average_precision",
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit=True,
            )

        search.fit(X_train, y_train_arr)
        best_pipe = search.best_estimator_
        cv_mean_ap = float(search.best_score_)
        cv_std_ap = float(search.cv_results_["std_test_score"][search.best_index_])

        # Out-of-fold probabilities on X_train strictly for unbiased threshold tuning
        oof_proba = cross_val_predict(
            best_pipe, X_train, y_train_arr, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        best_t, curve_df = optimize_threshold_oof(y_train_arr, oof_proba)
        oof_m = compute_business_metrics(y_train_arr, oof_proba, best_t)
        oof_m["model"] = name
        oof_m["cv_pr_auc_mean"] = round(cv_mean_ap, 4)
        oof_m["cv_pr_auc_std"] = round(cv_std_ap, 4)

        # Single-pass held-out test evaluation using OOF-locked threshold
        test_proba = best_pipe.predict_proba(X_test)[:, 1]
        test_m = compute_business_metrics(y_test_arr, test_proba, best_t)
        test_m["model"] = name

        oof_rows.append(oof_m)
        test_rows.append(test_m)
        fitted_models[name] = best_pipe
        oof_curves[name] = curve_df
        test_probas[name] = test_proba
        best_params_by_model[name] = to_serializable(search.best_params_)
        thresholds_by_model[name] = best_t

        print(
            f"  Done | CV PR-AUC={cv_mean_ap:.4f} (+/- {cv_std_ap:.4f}) | "
            f"OOF t*={best_t:.2f} | OOF Net=${oof_m['net_savings_usd']:,.0f}"
        )

    oof_df = pd.DataFrame(oof_rows).sort_values(
        by=["pr_auc", "net_savings_usd"], ascending=[False, False]
    )
    test_df = pd.DataFrame(test_rows).set_index("model").loc[oof_df["model"]].reset_index()

    winner_name = str(oof_df.iloc[0]["model"])
    winner_threshold = float(thresholds_by_model[winner_name])
    winner_pipe = fitted_models[winner_name]
    winner_test_proba = test_probas[winner_name]

    winner_test_default = compute_business_metrics(y_test_arr, winner_test_proba, 0.50)
    winner_test_tuned = compute_business_metrics(
        y_test_arr, winner_test_proba, winner_threshold
    )

    display_cols = [
        "model",
        "threshold",
        "recall",
        "precision",
        "f1",
        "pr_auc",
        "roc_auc",
        "brier",
        "flagged_rate",
        "net_savings_usd",
    ]

    print("\n" + "=" * 76)
    print("OUT-OF-FOLD CV MODEL COMPARISON (Ranked by OOF PR-AUC — Selection Set)")
    print("=" * 76)
    print(oof_df[display_cols].round(4).to_string(index=False))

    print("\n" + "=" * 76)
    print("HELD-OUT TEST MODEL COMPARISON (Evaluated Once with OOF-Locked t*)")
    print("=" * 76)
    print(test_df[display_cols].round(4).to_string(index=False))

    print("\n" + "=" * 76)
    print(f"SELECTED FINAL MODEL: {winner_name}")
    print("=" * 76)
    print(f"Best CV params:          {best_params_by_model[winner_name]}")
    print(f"OOF-tuned threshold t*:  {winner_threshold:.2f}")
    print("\nHeld-Out Test Confusion Matrix at Default t = 0.50:")
    print(
        f"  TN={winner_test_default['tn']}  FP={winner_test_default['fp']}  "
        f"FN={winner_test_default['fn']}  TP={winner_test_default['tp']} | "
        f"Recall={winner_test_default['recall']:.3f}, Prec={winner_test_default['precision']:.3f}, "
        f"F1={winner_test_default['f1']:.3f}, Net=${winner_test_default['net_savings_usd']:,.0f}"
    )
    print(f"\nHeld-Out Test Confusion Matrix at Business-Cost Optimal t* = {winner_threshold:.2f}:")
    print(
        f"  TN={winner_test_tuned['tn']}  FP={winner_test_tuned['fp']}  "
        f"FN={winner_test_tuned['fn']}  TP={winner_test_tuned['tp']} | "
        f"Recall={winner_test_tuned['recall']:.3f}, Prec={winner_test_tuned['precision']:.3f}, "
        f"F1={winner_test_tuned['f1']:.3f}, Net=${winner_test_tuned['net_savings_usd']:,.0f}"
    )

    # Save charts
    p5 = plot_model_comparison_curves(y_test_arr, test_probas, winner_name)
    p6 = plot_threshold_business_cost(oof_curves[winner_name], winner_threshold, winner_name)
    p7 = plot_confusion_matrices(winner_test_default, winner_test_tuned, winner_name)

    # Save winning model and structured JSON report for Phases 4 & 5
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "final_model.joblib"
    joblib.dump(winner_pipe, model_path)

    report_payload = {
        "winner_model": winner_name,
        "winner_params": best_params_by_model[winner_name],
        "optimal_threshold": winner_threshold,
        "business_assumptions": {
            "replacement_cost_usd": REPLACEMENT_COST_USD,
            "action_cost_usd": ACTION_COST_USD,
            "retention_success_rate": RETENTION_SUCCESS_RATE,
            "max_flagged_rate_guardrail": MAX_FLAGGED_RATE,
        },
        "oof_comparison": to_serializable(oof_df.to_dict(orient="records")),
        "test_comparison": to_serializable(test_df.to_dict(orient="records")),
        "winner_test_at_default_0_50": to_serializable(winner_test_default),
        "winner_test_at_optimal_t": to_serializable(winner_test_tuned),
        "all_best_params": best_params_by_model,
    }
    report_path = REPORTS_DIR / "phase3_model_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print("\nSaved artifacts:")
    print(f"  - {model_path}")
    print(f"  - {report_path}")
    print(f"  - {p5}")
    print(f"  - {p6}")
    print(f"  - {p7}")
    print("\nPHASE 3 COMPLETE.")


if __name__ == "__main__":
    main()