import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TARGET_COL,
)
from src.features import CATEGORICAL_COLS

LOW_RISK_MAX = 0.18

IMPACT_SCENARIOS = [
    {
        "name": "Conservative",
        "replacement_cost_usd": 12000.0,
        "action_cost_usd": 2000.0,
        "retention_success_rate": 0.20,
    },
    {
        "name": "Base (Phase 3)",
        "replacement_cost_usd": 15000.0,
        "action_cost_usd": 1500.0,
        "retention_success_rate": 0.30,
    },
    {
        "name": "Optimistic",
        "replacement_cost_usd": 20000.0,
        "action_cost_usd": 1500.0,
        "retention_success_rate": 0.40,
    },
]

RETENTION_PLAYBOOK = [
    {
        "tier": "High Risk (>= 33%)",
        "driver": "Overtime & Burnout (OverTime = Yes, high OverTimeDisengagement)",
        "hr_action": "Run an immediate manager workload audit; cap overtime for 60 days, rebalance sprint/shift load, or approve temporary backfill.",
        "kpi": "Overtime hours cut >= 30% in 30 days; 6-month retention rate of flagged staff.",
    },
    {
        "tier": "High Risk (>= 33%)",
        "driver": "Below-Peer Pay (Low MonthlyIncome or IncomeVsRoleMedian < 0.90)",
        "hr_action": "Conduct an off-cycle market comp review against internal role bands; pair salary adjustment with clear equity or bonus milestones.",
        "kpi": "Pay ratio moved >= 0.95 of role median within 1 quarter; voluntary exit rate in under-band group.",
    },
    {
        "tier": "High Risk (>= 33%)",
        "driver": "Early-Tenure Flight Risk (YearsAtCompany <= 2, high-turnover roles)",
        "hr_action": "Schedule a structured 30-60-90 stay interview with HRBP, assign a peer mentor, and clarify 12-month skill progression.",
        "kpi": "First-year and second-year retention rate; stay-interview action completion rate (>= 90%).",
    },
    {
        "tier": "Medium Risk (18% - 33%)",
        "driver": "Low Sentiment / Work-Life Strain (SatisfactionIndex <= 2.5)",
        "hr_action": "Initiate a supportive manager 1:1 focused on role blockers, flexible scheduling/hybrid options, and team environment friction.",
        "kpi": "Pulse satisfaction score lift >= +0.5 points over next 2 quarters; movement from Medium to Low tier.",
    },
    {
        "tier": "Medium Risk (18% - 33%)",
        "driver": "Career Stagnation (High PromotionGapRatio or RoleTenureRatio)",
        "hr_action": "Create a written 6-month growth plan covering internal mobility tracks, stretch assignments, or targeted upskilling.",
        "kpi": "Internal transfer/promotion rate for tenured staff; training completion rate.",
    },
    {
        "tier": "Low Risk (< 18%)",
        "driver": "Baseline / Stable Engagement",
        "hr_action": "Maintain standard quarterly check-ins, annual pay benchmarking, and recognition cadence without unnecessary intervention spend.",
        "kpi": "Annualized voluntary attrition held below 12% in Low-Risk cohort; zero over-intervention spend.",
    },
]

NAVY = "#1B2A4A"
CORAL = "#D95D39"
TEAL = "#2A9D8F"
AMBER = "#D99B26"
MUTED = "#6B7280"


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def load_artifacts():
    model_path = MODELS_DIR / "final_model.joblib"
    phase3_path = REPORTS_DIR / "phase3_model_results.json"
    if not model_path.exists() or not phase3_path.exists():
        raise FileNotFoundError(
            "Phase 3 artifacts missing. Run `python -m src.phase3_modeling` first."
        )

    pipeline = joblib.load(model_path)
    with open(phase3_path, "r", encoding="utf-8") as f:
        phase3_meta = json.load(f)

    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv")[TARGET_COL].astype(int)
    threshold = float(phase3_meta["optimal_threshold"])

    return pipeline, phase3_meta, X_test, y_test, threshold


def map_transformed_to_parent(transformed_name: str) -> str:
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__") :]
    if transformed_name.startswith("cat__"):
        stripped = transformed_name[len("cat__") :]
        for col in CATEGORICAL_COLS:
            if stripped == col or stripped.startswith(f"{col}_"):
                return col
        return stripped
    return transformed_name


def compute_exact_shap(pipeline, X_test: pd.DataFrame) -> dict:
    fe_step = pipeline.named_steps["features"]
    prep_step = pipeline.named_steps["preprocess"]
    model_step = pipeline.named_steps["model"]

    X_test_eng = fe_step.transform(X_test)
    X_test_trans = prep_step.transform(X_test_eng)
    feature_names = list(prep_step.get_feature_names_out())

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    assert np.allclose(
        y_proba, model_step.predict_proba(X_test_trans)[:, 1], atol=1e-9
    ), "Pipeline probability mismatch vs. manual transform."

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        explainer = shap.TreeExplainer(model_step)
        raw_shap = explainer.shap_values(X_test_trans)

    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=float)
    elif np.ndim(raw_shap) == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_vals = np.asarray(raw_shap, dtype=float)

    raw_base = explainer.expected_value
    if isinstance(raw_base, (list, tuple, np.ndarray)):
        arr_base = np.asarray(raw_base, dtype=float).ravel()
        base_val = float(arr_base[1] if len(arr_base) > 1 else arr_base[0])
    else:
        base_val = float(raw_base)

    # Verify exact TreeSHAP additivity against predicted probabilities
    reconstructed = sigmoid(base_val + shap_vals.sum(axis=1))
    max_diff = float(np.max(np.abs(reconstructed - y_proba)))
    assert max_diff < 1e-4, f"SHAP additivity check failed (max diff={max_diff:.6f})."

    # Group one-hot dummy SHAP values back to exact parent features
    parent_map = {}
    for idx, fname in enumerate(feature_names):
        parent = map_transformed_to_parent(fname)
        parent_map.setdefault(parent, []).append(idx)

    grouped_names = list(parent_map.keys())
    grouped_shap = np.column_stack(
        [shap_vals[:, idxs].sum(axis=1) for idxs in parent_map.values()]
    )
    assert np.allclose(
        grouped_shap.sum(axis=1), shap_vals.sum(axis=1), atol=1e-9
    ), "Grouped SHAP sum does not match raw SHAP sum."

    global_rows = []
    for col_idx, parent in enumerate(grouped_names):
        vals = grouped_shap[:, col_idx]
        mean_abs = float(np.mean(np.abs(vals)))
        if parent in X_test_eng.columns and pd.api.types.is_numeric_dtype(X_test_eng[parent]):
            corr = float(np.corrcoef(X_test_eng[parent].values, vals)[0, 1])
            if np.isnan(corr):
                direction = "Mixed / constant"
            elif corr > 0.15:
                direction = "Higher value increases risk"
            elif corr < -0.15:
                direction = "Higher value lowers risk"
            else:
                direction = "Non-linear / mixed"
        else:
            direction = "Category-dependent"
        global_rows.append(
            {
                "feature": parent,
                "mean_abs_shap": round(mean_abs, 4),
                "direction": direction,
            }
        )

    global_df = (
        pd.DataFrame(global_rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "X_test_eng": X_test_eng,
        "X_test_trans": X_test_trans,
        "feature_names": feature_names,
        "shap_vals": shap_vals,
        "base_val": base_val,
        "max_additivity_diff": max_diff,
        "grouped_names": grouped_names,
        "grouped_shap": grouped_shap,
        "global_df": global_df,
        "y_proba": y_proba,
    }


def select_individual_profiles(
    X_test_eng: pd.DataFrame,
    y_test: pd.Series,
    y_proba: np.ndarray,
    grouped_names: list[str],
    grouped_shap: np.ndarray,
    threshold: float,
) -> list[dict]:
    # Deterministic, representative cases across High, Medium, and Low risk tiers
    high_candidates = np.where((y_proba >= threshold) & (y_test.values == 1))[0]
    high_idx = (
        int(high_candidates[np.argmax(y_proba[high_candidates])])
        if len(high_candidates) > 0
        else int(np.argmax(y_proba))
    )

    med_candidates = np.where((y_proba >= LOW_RISK_MAX) & (y_proba < threshold))[0]
    med_target = (LOW_RISK_MAX + threshold) / 2.0
    med_idx = (
        int(med_candidates[np.argmin(np.abs(y_proba[med_candidates] - med_target))])
        if len(med_candidates) > 0
        else int(np.argmin(np.abs(y_proba - med_target)))
    )

    low_candidates = np.where((y_proba < LOW_RISK_MAX) & (y_test.values == 0))[0]
    low_target = float(np.percentile(y_proba[low_candidates], 25)) if len(low_candidates) > 0 else 0.05
    low_idx = (
        int(low_candidates[np.argmin(np.abs(y_proba[low_candidates] - low_target))])
        if len(low_candidates) > 0
        else int(np.argmin(y_proba))
    )

    profiles = []
    for label, idx in [
        ("High Risk Case", high_idx),
        ("Medium Risk Case", med_idx),
        ("Low Risk Case", low_idx),
    ]:
        row = X_test_eng.iloc[idx]
        contribs = grouped_shap[idx]
        order = np.argsort(np.abs(contribs))[::-1][:6]
        top_factors = []
        for f_idx in order:
            fname = grouped_names[f_idx]
            raw_val = row[fname]
            if isinstance(raw_val, (float, np.floating)):
                val_str = f"{raw_val:.2f}"
            else:
                val_str = str(raw_val)
            top_factors.append(
                {
                    "feature": fname,
                    "value": val_str,
                    "shap_log_odds": round(float(contribs[f_idx]), 4),
                }
            )

        prob = float(y_proba[idx])
        tier = "High" if prob >= threshold else ("Medium" if prob >= LOW_RISK_MAX else "Low")
        profiles.append(
            {
                "case_label": label,
                "test_row_index": idx,
                "actual_attrition": "Yes" if int(y_test.iloc[idx]) == 1 else "No",
                "predicted_prob": round(prob, 4),
                "risk_tier": tier,
                "snapshot": {
                    "JobRole": str(row["JobRole"]),
                    "Age": int(row["Age"]),
                    "OverTime": str(row["OverTime"]),
                    "MonthlyIncome": int(row["MonthlyIncome"]),
                    "YearsAtCompany": int(row["YearsAtCompany"]),
                    "SatisfactionIndex": round(float(row["SatisfactionIndex"]), 2),
                },
                "top_factors": top_factors,
            }
        )
    return profiles


def compute_fairness_audit(
    X_test: pd.DataFrame, y_test: pd.Series, y_proba: np.ndarray, threshold: float
) -> dict:
    audit_df = pd.DataFrame(
        {
            "y_true": y_test.values,
            "y_proba": y_proba,
            "y_pred": (y_proba >= threshold).astype(int),
            "Gender": X_test["Gender"].astype(str).values,
            "AgeGroup": pd.cut(
                X_test["Age"],
                bins=[17, 29, 39, 49, 100],
                labels=["18-29", "30-39", "40-49", "50+"],
            ).astype(str),
        }
    )

    results = {}
    for group_col in ["Gender", "AgeGroup"]:
        group_rows = []
        for grp_val, sub in audit_df.groupby(group_col, sort=True):
            tn, fp, fn, tp = confusion_matrix(
                sub["y_true"], sub["y_pred"], labels=[0, 1]
            ).ravel()
            n_grp = len(sub)
            actual_pos = int(tp + fn)
            flag_rate = float(sub["y_pred"].mean())
            actual_rate = float(sub["y_true"].mean())
            mean_prob = float(sub["y_proba"].mean())
            recall = float(tp / actual_pos) if actual_pos > 0 else 0.0
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

            group_rows.append(
                {
                    "group": str(grp_val),
                    "n": int(n_grp),
                    "actual_leavers": actual_pos,
                    "actual_rate": round(actual_rate, 4),
                    "mean_pred_prob": round(mean_prob, 4),
                    "calibration_gap": round(mean_prob - actual_rate, 4),
                    "flag_rate": round(flag_rate, 4),
                    "recall": round(recall, 4),
                    "fpr": round(fpr, 4),
                    "precision": round(precision, 4),
                    "small_sample_warning": bool(actual_pos < 10),
                }
            )

        gdf = pd.DataFrame(group_rows)
        max_sr = float(gdf["flag_rate"].max())
        min_sr = float(gdf["flag_rate"].min())
        dp_diff = max_sr - min_sr
        di_ratio = (min_sr / max_sr) if max_sr > 0 else 1.0
        eo_diff = float(gdf["recall"].max() - gdf["recall"].min())

        results[group_col] = {
            "groups": group_rows,
            "summary": {
                "demographic_parity_diff": round(dp_diff, 4),
                "disparate_impact_ratio": round(di_ratio, 4),
                "equal_opportunity_diff": round(eo_diff, 4),
            },
        }
    return results


def compute_tiers_and_savings(
    y_test: pd.Series, y_proba: np.ndarray, threshold: float
) -> tuple[list[dict], list[dict]]:
    tier_labels = np.where(
        y_proba >= threshold,
        f"High (>= {threshold:.0%})",
        np.where(
            y_proba >= LOW_RISK_MAX,
            f"Medium ({LOW_RISK_MAX:.0%}-{threshold:.0%})",
            f"Low (< {LOW_RISK_MAX:.0%})",
        ),
    )
    tier_df = pd.DataFrame({"tier": tier_labels, "y_true": y_test.values, "y_proba": y_proba})
    ordered_tiers = [
        f"Low (< {LOW_RISK_MAX:.0%})",
        f"Medium ({LOW_RISK_MAX:.0%}-{threshold:.0%})",
        f"High (>= {threshold:.0%})",
    ]
    total_n = len(tier_df)
    total_leavers = int(tier_df["y_true"].sum())

    tier_summary = []
    for t in ordered_tiers:
        sub = tier_df[tier_df["tier"] == t]
        cnt = len(sub)
        leavers = int(sub["y_true"].sum())
        tier_summary.append(
            {
                "tier": t,
                "employees": int(cnt),
                "workforce_share": round(cnt / total_n, 4),
                "actual_leavers": leavers,
                "actual_attrition_rate": round(leavers / cnt, 4) if cnt > 0 else 0.0,
                "share_of_all_leavers": round(leavers / total_leavers, 4) if total_leavers > 0 else 0.0,
            }
        )

    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test.values, y_pred, labels=[0, 1]).ravel()
    flagged = int(tp + fp)
    scale_to_full_org = 5.0  # 1,470 / 294 illustrative full-dataset cohort multiplier

    savings_rows = []
    for sc in IMPACT_SCENARIOS:
        gross_avoided = sc["replacement_cost_usd"] * tp * sc["retention_success_rate"]
        action_spend = sc["action_cost_usd"] * flagged
        net_test = gross_avoided - action_spend
        roi_pct = (net_test / action_spend * 100.0) if action_spend > 0 else 0.0

        savings_rows.append(
            {
                "scenario": sc["name"],
                "replacement_cost_usd": sc["replacement_cost_usd"],
                "action_cost_usd": sc["action_cost_usd"],
                "retention_success_rate": sc["retention_success_rate"],
                "test_tp": int(tp),
                "test_flagged": flagged,
                "test_gross_avoided_usd": round(gross_avoided, 2),
                "test_action_spend_usd": round(action_spend, 2),
                "test_net_savings_usd": round(net_test, 2),
                "roi_pct": round(roi_pct, 1),
                "illustrative_full_1470_net_usd": round(net_test * scale_to_full_org, 2),
            }
        )

    return tier_summary, savings_rows


def plot_global_shap(shap_out: dict) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Top 12 grouped features by mean |SHAP|
    top12 = shap_out["global_df"].head(12).iloc[::-1]
    colors = [
        CORAL if "increases" in d else (TEAL if "lowers" in d else NAVY)
        for d in top12["direction"]
    ]
    axes[0].barh(top12["feature"], top12["mean_abs_shap"], color=colors)
    for idx, val in enumerate(top12["mean_abs_shap"]):
        axes[0].text(val + 0.006, idx, f"{val:.3f}", va="center", fontsize=8.5)
    axes[0].set_title(
        "Global Attrition Drivers (Top 12 Grouped Features)",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
    )
    axes[0].set_xlabel("Mean |SHAP Value| (Log-Odds Impact, Held-Out Test)")
    axes[0].set_ylabel("Feature")
    axes[0].set_xlim(0, top12["mean_abs_shap"].max() * 1.18)
    axes[0].grid(axis="x", alpha=0.25)

    # Right: Signed SHAP distribution across top 10 transformed features
    mean_abs_raw = np.mean(np.abs(shap_out["shap_vals"]), axis=0)
    top10_raw_idx = np.argsort(mean_abs_raw)[::-1][:10][::-1]
    clean_labels = [
        shap_out["feature_names"][i].replace("num__", "").replace("cat__", "")
        for i in top10_raw_idx
    ]

    rng = np.random.default_rng(42)
    for y_pos, f_idx in enumerate(top10_raw_idx):
        s_vals = shap_out["shap_vals"][:, f_idx]
        f_vals = shap_out["X_test_trans"][:, f_idx]
        vmin, vmax = np.percentile(f_vals, 5), np.percentile(f_vals, 95)
        norm_vals = np.clip((f_vals - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
        jitter = rng.uniform(-0.22, 0.22, size=len(s_vals))
        sc = axes[1].scatter(
            s_vals,
            np.full_like(s_vals, y_pos, dtype=float) + jitter,
            c=norm_vals,
            cmap="coolwarm",
            s=14,
            alpha=0.75,
            edgecolors="none",
        )

    axes[1].axvline(0.0, color=MUTED, linestyle="--", linewidth=1)
    axes[1].set_yticks(range(len(clean_labels)))
    axes[1].set_yticklabels(clean_labels, fontsize=8.5)
    axes[1].set_title(
        "Direction of Effect (Red = High Feature Value, Blue = Low)",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
    )
    axes[1].set_xlabel("SHAP Value (Negative = Lower Risk, Positive = Higher Risk)")
    axes[1].grid(axis="x", alpha=0.25)
    cbar = fig.colorbar(sc, ax=axes[1], pad=0.02, fraction=0.04)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])

    top3 = ", ".join(shap_out["global_df"]["feature"].head(3).tolist())
    takeaway = f"Takeaway: Exact TreeSHAP identifies {top3} as the top three global drivers of attrition risk."
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "08_shap_global_importance.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_individual_profiles(profiles: list[dict]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    for ax, prof in zip(axes, profiles):
        factors = prof["top_factors"][::-1]
        labels = [f"{f['feature']}={f['value']}" for f in factors]
        vals = [f["shap_log_odds"] for f in factors]
        colors = [CORAL if v > 0 else TEAL for v in vals]

        ax.barh(labels, vals, color=colors, height=0.58)
        ax.axvline(0.0, color=MUTED, linestyle="--", linewidth=1)
        pad = max(abs(min(vals)), abs(max(vals)), 0.1) * 0.35
        ax.set_xlim(min(vals) - pad, max(vals) + pad)

        for idx, v in enumerate(vals):
            ha = "left" if v >= 0 else "right"
            offset = 0.02 if v >= 0 else -0.02
            ax.text(v + offset, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

        snap = prof["snapshot"]
        ax.set_title(
            f"{prof['case_label']} ({prof['risk_tier']})\n"
            f"Pred: {prof['predicted_prob']:.1%} | Actual: {prof['actual_attrition']}\n"
            f"{snap['JobRole']}, OT={snap['OverTime']}, ${snap['MonthlyIncome']:,}/mo",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )
        ax.set_xlabel("SHAP Contribution (Log-Odds)")
        ax.grid(axis="x", alpha=0.25)

    takeaway = (
        "Takeaway: Individual SHAP profiles translate model probabilities into concrete HR talking points "
        "(coral pushes exit risk up; teal pulls risk down)."
    )
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "09_shap_individual_profiles.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_fairness_audit(fairness: dict, threshold: float) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    for ax, group_col, title in [
        (axes[0], "Gender", "Fairness Check by Gender (Held-Out Test)"),
        (axes[1], "AgeGroup", "Fairness Check by Age Group (Held-Out Test)"),
    ]:
        gdf = pd.DataFrame(fairness[group_col]["groups"])
        x = np.arange(len(gdf))
        w = 0.25

        b1 = ax.bar(x - w, gdf["actual_rate"] * 100, width=w, color=NAVY, label="Actual Attrition %")
        b2 = ax.bar(x, gdf["mean_pred_prob"] * 100, width=w, color=TEAL, label="Mean Predicted Risk %")
        b3 = ax.bar(x + w, gdf["flag_rate"] * 100, width=w, color=CORAL, label=f"Flagged % (t*={threshold:.2f})")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.7,
                    f"{h:.1f}%",
                    ha="center",
                    fontsize=7.5,
                )

        xlabels = [
            f"{row['group']}\n(n={row['n']}, pos={row['actual_leavers']})"
            for _, row in gdf.iterrows()
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, max(gdf[["actual_rate", "mean_pred_prob", "flag_rate"]].max()) * 100 + 10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=True, fontsize=8.5)

    takeaway = (
        "Takeaway: Comparing flag rates directly against actual attrition and mean predicted risk "
        "distinguishes real base-rate differences (early-career turnover) from miscalibration."
    )
    fig.suptitle(takeaway, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = FIGURES_DIR / "10_fairness_audit.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=" * 76)
    print("PHASE 4: EXPLAINABILITY (SHAP), FAIRNESS AUDIT & BUSINESS IMPACT")
    print("=" * 76)

    pipeline, phase3_meta, X_test, y_test, threshold = load_artifacts()
    print(f"Loaded model: {phase3_meta['winner_model']} | Locked threshold t*: {threshold:.2f}")

    # 1. Exact TreeSHAP
    shap_out = compute_exact_shap(pipeline, X_test)
    print(
        f"TreeSHAP additivity verified: max |reconstructed_p - model_p| = "
        f"{shap_out['max_additivity_diff']:.2e}"
    )

    print("\nTop 12 Global Attrition Drivers (Grouped Mean |SHAP|, Held-Out Test):")
    print(shap_out["global_df"].head(12).to_string(index=False))

    # 2. Individual SHAP cases
    profiles = select_individual_profiles(
        shap_out["X_test_eng"],
        y_test,
        shap_out["y_proba"],
        shap_out["grouped_names"],
        shap_out["grouped_shap"],
        threshold,
    )
    print("\nIndividual Employee SHAP Explanations (3 Representative Test Cases):")
    for prof in profiles:
        snap = prof["snapshot"]
        print(
            f"\n  [{prof['case_label']}] Test Row #{prof['test_row_index']} | "
            f"Pred={prof['predicted_prob']:.1%} ({prof['risk_tier']}) | "
            f"Actual={prof['actual_attrition']}"
        )
        print(
            f"    Profile: {snap['JobRole']}, Age={snap['Age']}, OT={snap['OverTime']}, "
            f"Income=${snap['MonthlyIncome']:,}, Tenure={snap['YearsAtCompany']}y, "
            f"SatIdx={snap['SatisfactionIndex']}"
        )
        for f in prof["top_factors"][:4]:
            arrow = "UP  " if f["shap_log_odds"] > 0 else "DOWN"
            print(f"      - {f['feature']} ({f['value']}): {f['shap_log_odds']:+.3f} log-odds ({arrow})")

    # 3. Fairness Audit
    fairness = compute_fairness_audit(X_test, y_test, shap_out["y_proba"], threshold)
    for group_col in ["Gender", "AgeGroup"]:
        print(f"\nFairness Audit — {group_col} (Held-Out Test, t* = {threshold:.2f}):")
        gdf = pd.DataFrame(fairness[group_col]["groups"])
        print(gdf.to_string(index=False))
        s = fairness[group_col]["summary"]
        print(
            f"  Summary: Demographic Parity Diff={s['demographic_parity_diff']:.3f} | "
            f"Disparate Impact Ratio={s['disparate_impact_ratio']:.3f} | "
            f"Equal Opportunity Diff={s['equal_opportunity_diff']:.3f}"
        )

    # 4. Risk Tiers & Business Impact Scenarios
    tier_summary, savings_rows = compute_tiers_and_savings(y_test, shap_out["y_proba"], threshold)
    print("\nRisk Tier Calibration (Held-Out Test, n=294):")
    print(pd.DataFrame(tier_summary).to_string(index=False))

    print("\nBusiness Impact Sensitivity (Assumptions Labeled Explicitly):")
    print(pd.DataFrame(savings_rows).to_string(index=False))

    # 5. Save figures & structured JSON for Phase 5 ExitRadar website
    p8 = plot_global_shap(shap_out)
    p9 = plot_individual_profiles(profiles)
    p10 = plot_fairness_audit(fairness, threshold)

    payload = {
        "model": phase3_meta["winner_model"],
        "threshold": threshold,
        "low_risk_max": LOW_RISK_MAX,
        "shap_base_value_log_odds": round(shap_out["base_val"], 6),
        "shap_max_additivity_diff": shap_out["max_additivity_diff"],
        "global_shap_top15": shap_out["global_df"].head(15).to_dict(orient="records"),
        "individual_profiles": profiles,
        "fairness_audit": fairness,
        "risk_tiers": tier_summary,
        "business_impact_scenarios": savings_rows,
        "retention_playbook": RETENTION_PLAYBOOK,
        "ethics_statement": (
            "ExitRadar is built on synthetic IBM HR data and is designed strictly as a "
            "decision-support tool to guide proactive retention check-ins, workload relief, "
            "and compensation reviews. Risk scores must never be used to penalize, demote, "
            "withhold opportunities from, or dismiss any employee."
        ),
    }

    out_json = REPORTS_DIR / "phase4_explainability_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved artifacts:")
    print(f"  - {out_json}")
    print(f"  - {p8}")
    print(f"  - {p9}")
    print(f"  - {p10}")
    print("\nPHASE 4 COMPLETE.")


if __name__ == "__main__":
    main()