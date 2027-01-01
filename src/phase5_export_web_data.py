import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import (
    KNOWN_DROP_COLS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COL,
    WEB_DATA_DIR,
)
from src.features import ALL_NUMERIC_COLS, BASE_NUMERIC_COLS, CATEGORICAL_COLS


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


def flatten_lgbm_tree(node: dict, nodes: list) -> tuple[int, float, float]:
    """Flatten a LightGBM tree into compact arrays while computing exact subtree expectations."""
    idx = len(nodes)
    if "leaf_value" in node:
        val = float(node["leaf_value"])
        cnt = float(node.get("leaf_count", 1.0))
        nodes.append([-1, val])
        return idx, val, cnt

    assert node.get("decision_type") == "<=", (
        f"Unexpected LightGBM decision_type: {node.get('decision_type')}"
    )
    # Reserve slot before recursing so parent index is fixed
    nodes.append(None)
    left_idx, left_val, left_cnt = flatten_lgbm_tree(node["left_child"], nodes)
    right_idx, right_val, right_cnt = flatten_lgbm_tree(node["right_child"], nodes)

    total_cnt = left_cnt + right_cnt
    expected_val = (
        (left_val * left_cnt + right_val * right_cnt) / total_cnt
        if total_cnt > 0
        else 0.5 * (left_val + right_val)
    )
    nodes[idx] = [
        int(node["split_feature"]),
        float(node["threshold"]),
        int(left_idx),
        int(right_idx),
        float(expected_val),
    ]
    return idx, expected_val, total_cnt


def eval_flattened_trees(trees: list, x_row: np.ndarray) -> float:
    total = 0.0
    for tree in trees:
        idx = 0
        while True:
            node = tree[idx]
            if node[0] == -1:
                total += node[1]
                break
            idx = node[2] if x_row[node[0]] <= node[1] else node[3]
    return total


def export_model_json(pipeline, phase3_meta: dict, X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    fe = pipeline.named_steps["features"]
    prep = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    feature_names = list(prep.get_feature_names_out())
    feature_parents = [map_transformed_to_parent(f) for f in feature_names]

    # Build exact OHE schema matching sklearn OneHotEncoder(drop="if_binary")
    ohe_schema = []
    rebuilt_cat_names = []
    for k, col in enumerate(CATEGORICAL_COLS):
        cats = [str(c) for c in ohe.categories_[k]]
        drop_idx = None
        if getattr(ohe, "drop_idx_", None) is not None and ohe.drop_idx_[k] is not None:
            drop_idx = int(ohe.drop_idx_[k])
        kept = [c for j, c in enumerate(cats) if drop_idx is None or j != drop_idx]
        ohe_schema.append({"column": col, "categories": cats, "kept": kept})
        for c in kept:
            rebuilt_cat_names.append(f"cat__{col}_{c}")

    expected_names = [f"num__{c}" for c in ALL_NUMERIC_COLS] + rebuilt_cat_names
    assert expected_names == feature_names, (
        "Exported feature order does not match fitted ColumnTransformer."
    )

    # Flatten all LightGBM trees
    model_dump = model.booster_.dump_model()
    trees = []
    for t_info in model_dump["tree_info"]:
        flat_nodes = []
        flatten_lgbm_tree(t_info["tree_structure"], flat_nodes)
        trees.append(flat_nodes)

    # Verify exact mathematical parity against LightGBM across all 294 held-out test rows
    X_test_eng = fe.transform(X_test)
    X_test_trans = prep.transform(X_test_eng)
    py_raw = model.predict(X_test_trans, raw_score=True)
    py_proba = pipeline.predict_proba(X_test)[:, 1]

    manual_raw = np.array([eval_flattened_trees(trees, row) for row in X_test_trans])
    raw_offset = float(np.mean(py_raw - manual_raw))
    max_raw_err = float(np.max(np.abs((manual_raw + raw_offset) - py_raw)))
    assert max_raw_err < 1e-9, f"Flattened tree raw score mismatch: {max_raw_err:.2e}"

    manual_proba = 1.0 / (1.0 + np.exp(-(manual_raw + raw_offset)))
    max_prob_err = float(np.max(np.abs(manual_proba - py_proba)))
    assert max_prob_err < 1e-9, f"Flattened tree probability mismatch: {max_prob_err:.2e}"

    # Workforce baseline defaults from X_train (medians for numeric, modes for categorical)
    defaults = {}
    for col in BASE_NUMERIC_COLS:
        med = float(X_train[col].median())
        defaults[col] = int(round(med)) if pd.api.types.is_integer_dtype(X_train[col]) else round(med, 2)
    for col in CATEGORICAL_COLS:
        defaults[col] = str(X_train[col].mode().iloc[0])

    # Valid category options and numeric ranges for UI controls
    numeric_bounds = {}
    for col in BASE_NUMERIC_COLS:
        numeric_bounds[col] = {
            "min": int(X_train[col].min()),
            "max": int(X_train[col].max()),
            "median": defaults[col],
        }

    model_export = {
        "model_name": phase3_meta["winner_model"],
        "threshold": float(phase3_meta["optimal_threshold"]),
        "low_risk_max": 0.18,
        "raw_offset": raw_offset,
        "base_numeric_cols": BASE_NUMERIC_COLS,
        "all_numeric_cols": ALL_NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "feature_names": feature_names,
        "feature_parents": feature_parents,
        "role_income_medians": {str(k): float(v) for k, v in fe.role_income_medians_.items()},
        "global_income_median": float(fe.global_income_median_),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "ohe_schema": ohe_schema,
        "defaults": defaults,
        "numeric_bounds": numeric_bounds,
        "trees": trees,
    }

    print(
        f"Exported {len(trees)} LightGBM trees ({sum(len(t) for t in trees):,} nodes) | "
        f"Python parity check across n={len(X_test)}: max |prob diff| = {max_prob_err:.2e}"
    )
    return model_export


def export_parity_samples(
    pipeline, X_test: pd.DataFrame, y_test: pd.Series, phase4_meta: dict
) -> list[dict]:
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    order = np.argsort(y_proba)

    # Always include the 3 Phase 4 individual showcase cases, then fill to 20 stratified quantiles
    must_include = [int(p["test_row_index"]) for p in phase4_meta["individual_profiles"]]
    grid_indices = [int(order[i]) for i in np.linspace(0, len(order) - 1, 20, dtype=int)]

    selected = []
    for idx in must_include + grid_indices:
        if idx not in selected:
            selected.append(idx)
        if len(selected) == 20:
            break

    selected.sort(key=lambda i: float(y_proba[i]), reverse=True)
    input_cols = BASE_NUMERIC_COLS + CATEGORICAL_COLS

    samples = []
    for rank, idx in enumerate(selected, start=1):
        row = X_test.iloc[idx]
        features = {}
        for col in input_cols:
            val = row[col]
            features[col] = int(val) if isinstance(val, (np.integer, int)) else (
                float(val) if isinstance(val, (np.floating, float)) else str(val)
            )
        samples.append(
            {
                "sample_id": rank,
                "test_row_index": int(idx),
                "actual_attrition": int(y_test.iloc[idx]),
                "python_prob": float(y_proba[idx]),
                "features": features,
            }
        )
    return samples


def downsample_curve(x_arr: np.ndarray, y_arr: np.ndarray, max_points: int = 45) -> list[list[float]]:
    if len(x_arr) <= max_points:
        idxs = np.arange(len(x_arr))
    else:
        idxs = np.unique(np.linspace(0, len(x_arr) - 1, max_points, dtype=int))
    return [[round(float(x_arr[i]), 4), round(float(y_arr[i]), 4)] for i in idxs]


def export_dashboard_data(
    pipeline,
    phase3_meta: dict,
    phase4_meta: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    raw_df = pd.read_csv(RAW_DATA_PATH)
    raw_df = raw_df.drop(columns=[c for c in KNOWN_DROP_COLS if c in raw_df.columns])
    raw_df["AttritionFlag"] = (raw_df[TARGET_COL] == "Yes").astype(int)

    # Compact row-level records for real-time cross-filtering by Dept / Role / OverTime
    eda_records = []
    for row in raw_df.itertuples(index=False):
        eda_records.append(
            {
                "d": str(row.Department),
                "r": str(row.JobRole),
                "o": 1 if str(row.OverTime) == "Yes" else 0,
                "s": int(row.JobSatisfaction),
                "w": int(row.WorkLifeBalance),
                "i": int(row.MonthlyIncome),
                "t": int(row.YearsAtCompany),
                "m": int(row.DistanceFromHome),
                "a": int(row.Age),
                "y": int(row.AttritionFlag),
            }
        )

    roles_by_dept = {}
    for dept, sub in raw_df.groupby("Department"):
        roles_by_dept[str(dept)] = sorted(sub["JobRole"].unique().tolist())

    # Held-out test PR and ROC curves for winning LightGBM
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    prec, rec, _ = precision_recall_curve(y_test.values, y_proba)
    fpr, tpr, _ = roc_curve(y_test.values, y_proba)

    # Build simulator preset cards from the 3 exact Phase 4 representative test employees
    input_cols = BASE_NUMERIC_COLS + CATEGORICAL_COLS
    presets = []
    for prof in phase4_meta["individual_profiles"]:
        idx = int(prof["test_row_index"])
        row = X_test.iloc[idx]
        feat_dict = {}
        for col in input_cols:
            val = row[col]
            feat_dict[col] = int(val) if isinstance(val, (np.integer, int)) else (
                float(val) if isinstance(val, (np.floating, float)) else str(val)
            )
        presets.append(
            {
                "label": prof["case_label"],
                "risk_tier": prof["risk_tier"],
                "actual_attrition": prof["actual_attrition"],
                "predicted_prob": prof["predicted_prob"],
                "subtitle": (
                    f"{prof['snapshot']['JobRole']} | Age {prof['snapshot']['Age']} | "
                    f"OT: {prof['snapshot']['OverTime']} | ${prof['snapshot']['MonthlyIncome']:,}/mo"
                ),
                "features": feat_dict,
            }
        )

    ot_yes_rate = float(raw_df.loc[raw_df["OverTime"] == "Yes", "AttritionFlag"].mean())
    ot_no_rate = float(raw_df.loc[raw_df["OverTime"] == "No", "AttritionFlag"].mean())

    return {
        "meta": {
            "dataset_name": "IBM HR Analytics Employee Attrition (Synthetic)",
            "is_synthetic": True,
            "total_employees": int(len(raw_df)),
            "total_leavers": int(raw_df["AttritionFlag"].sum()),
            "attrition_rate": round(float(raw_df["AttritionFlag"].mean()), 4),
            "overtime_yes_rate": round(ot_yes_rate, 4),
            "overtime_no_rate": round(ot_no_rate, 4),
            "overtime_multiplier": round(ot_yes_rate / ot_no_rate, 2),
            "median_income_stayed": int(raw_df.loc[raw_df["AttritionFlag"] == 0, "MonthlyIncome"].median()),
            "median_income_left": int(raw_df.loc[raw_df["AttritionFlag"] == 1, "MonthlyIncome"].median()),
            "train_size": 1176,
            "test_size": int(len(X_test)),
            "test_leavers": int(y_test.sum()),
            "winner_model": phase3_meta["winner_model"],
            "optimal_threshold": float(phase3_meta["optimal_threshold"]),
            "low_risk_max": float(phase4_meta["low_risk_max"]),
        },
        "filters": {
            "departments": sorted(raw_df["Department"].unique().tolist()),
            "roles": sorted(raw_df["JobRole"].unique().tolist()),
            "roles_by_dept": roles_by_dept,
        },
        "eda_records": eda_records,
        "model_results": {
            "oof_comparison": phase3_meta["oof_comparison"],
            "test_comparison": phase3_meta["test_comparison"],
            "winner_test_default": phase3_meta["winner_test_at_default_0_50"],
            "winner_test_optimal": phase3_meta["winner_test_at_optimal_t"],
            "winner_curves": {
                "pr": downsample_curve(rec[::-1], prec[::-1]),
                "roc": downsample_curve(fpr, tpr),
            },
        },
        "shap": {
            "global_top12": phase4_meta["global_shap_top15"][:12],
            "presets": presets,
        },
        "fairness": phase4_meta["fairness_audit"],
        "risk_tiers": phase4_meta["risk_tiers"],
        "business_impact": phase4_meta["business_impact_scenarios"],
        "playbook": phase4_meta["retention_playbook"],
        "ethics_statement": phase4_meta["ethics_statement"],
    }


def main() -> None:
    print("=" * 76)
    print("PHASE 5A: EXPORTING MODEL & DASHBOARD DATA FOR SERVERLESS WEB APP")
    print("=" * 76)

    pipeline = joblib.load(MODELS_DIR / "final_model.joblib")
    with open(REPORTS_DIR / "phase3_model_results.json", "r", encoding="utf-8") as f:
        phase3_meta = json.load(f)
    with open(REPORTS_DIR / "phase4_explainability_results.json", "r", encoding="utf-8") as f:
        phase4_meta = json.load(f)

    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv")[TARGET_COL].astype(int)

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    model_export = export_model_json(pipeline, phase3_meta, X_train, X_test)
    parity_samples = export_parity_samples(pipeline, X_test, y_test, phase4_meta)
    dashboard_data = export_dashboard_data(pipeline, phase3_meta, phase4_meta, X_test, y_test)

    model_path = WEB_DATA_DIR / "model_export.json"
    parity_path = WEB_DATA_DIR / "parity_samples.json"
    dash_path = WEB_DATA_DIR / "dashboard_data.json"

    # Compact JSON (no whitespace padding) keeps Vercel static payload fast
    for path, obj in [
        (model_path, model_export),
        (parity_path, parity_samples),
        (dash_path, dashboard_data),
    ]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, separators=(",", ":"))
        kb = path.stat().st_size / 1024.0
        print(f"  Wrote {path} ({kb:.1f} KB)")

    print("\nPHASE 5A PYTHON EXPORT COMPLETE.")


if __name__ == "__main__":
    main()