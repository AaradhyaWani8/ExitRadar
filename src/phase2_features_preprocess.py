import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import train_test_split

from src.config import (
    FIGURES_DIR,
    KNOWN_DROP_COLS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
)
from src.features import (
    ALL_NUMERIC_COLS,
    CATEGORICAL_COLS,
    ENGINEERED_NUMERIC_COLS,
    FeatureEngineer,
    build_smotenc_prefix_steps,
    build_weighted_preprocessor,
    get_weighted_feature_names,
)

TEST_SIZE = 0.20
NAVY = "#1B2A4A"
CORAL = "#D95D39"
TEAL = "#2A9D8F"


def load_and_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(RAW_DATA_PATH)
    cols_to_drop = [c for c in KNOWN_DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    assert df.isna().sum().sum() == 0, "Raw data contains missing values."
    assert set(df[TARGET_COL].unique()) == {"Yes", "No"}, "Unexpected target values."

    X = df.drop(columns=[TARGET_COL])
    y = (df[TARGET_COL] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(set(X_test.index))
    return X_train, X_test, y_train, y_test


def audit_train_quirks(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    print("=" * 72)
    print("PHASE 2: TRAIN-ONLY DATA QUIRK AUDIT")
    print("=" * 72)

    train_df = X_train.copy()
    train_df["AttritionFlag"] = y_train.values

    rate_cols = ["MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "AttritionFlag"]
    print("\nPay-rate correlations (train only):")
    print(train_df[rate_cols].corr().round(3).to_string())

    wlb_audit = (
        train_df.groupby("WorkLifeBalance")
        .agg(
            count=("AttritionFlag", "count"),
            attrition_pct=("AttritionFlag", lambda s: s.mean() * 100),
            overtime_pct=("OverTime", lambda s: (s == "Yes").mean() * 100),
            median_income=("MonthlyIncome", "median"),
            median_tenure=("YearsAtCompany", "median"),
        )
        .round(2)
    )
    print("\nWorkLifeBalance breakdown (train only):")
    print(wlb_audit.to_string())

    fe = FeatureEngineer()
    X_train_eng = fe.fit_transform(X_train)
    X_train_eng["AttritionFlag"] = y_train.values

    rows = []
    for col in ENGINEERED_NUMERIC_COLS:
        stayed_med = X_train_eng.loc[X_train_eng["AttritionFlag"] == 0, col].median()
        left_med = X_train_eng.loc[X_train_eng["AttritionFlag"] == 1, col].median()
        rows.append(
            {
                "Feature": col,
                "Stayed_Median": round(float(stayed_med), 3),
                "Left_Median": round(float(left_med), 3),
                "Nulls": int(X_train_eng[col].isna().sum()),
            }
        )
    print("\nEngineered features (train only, Stayed vs Left medians):")
    print(pd.DataFrame(rows).to_string(index=False))

    expected_role_meds = X_train.groupby("JobRole")["MonthlyIncome"].median().to_dict()
    for role, expected_val in expected_role_meds.items():
        actual_val = fe.role_income_medians_[role]
        assert abs(actual_val - expected_val) < 1e-9, f"Median mismatch for {role}"
    assert abs(fe.global_income_median_ - float(X_train["MonthlyIncome"].median())) < 1e-9

    return X_train_eng


def plot_engineered_features(X_train_eng: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_cols = [
        ("IncomeVsRoleMedian", "Income vs. Role Median (1.0 = Role Peer)"),
        ("PromotionGapRatio", "Promotion Gap Ratio"),
        ("TenureRatio", "Tenure Ratio (Company / Total Career)"),
        ("SatisfactionIndex", "Satisfaction Index (1 to 4)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, (col, label) in zip(axes.flatten(), plot_cols):
        stayed = X_train_eng.loc[X_train_eng["AttritionFlag"] == 0, col].dropna()
        left = X_train_eng.loc[X_train_eng["AttritionFlag"] == 1, col].dropna()
        bp = ax.boxplot([stayed, left], showfliers=False, patch_artist=True, widths=0.45)
        bp["boxes"][0].set_facecolor(TEAL)
        bp["boxes"][1].set_facecolor(CORAL)
        for median in bp["medians"]:
            median.set_color("#111827")
            median.set_linewidth(2)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(
            [f"Stayed (med: {stayed.median():.2f})", f"Left (med: {left.median():.2f})"]
        )
        ax.set_title(f"{label} (Train Split)", fontsize=11, fontweight="bold", color=NAVY)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)

    inc_s = X_train_eng.loc[X_train_eng["AttritionFlag"] == 0, "IncomeVsRoleMedian"].median()
    inc_l = X_train_eng.loc[X_train_eng["AttritionFlag"] == 1, "IncomeVsRoleMedian"].median()
    sat_s = X_train_eng.loc[X_train_eng["AttritionFlag"] == 0, "SatisfactionIndex"].median()
    sat_l = X_train_eng.loc[X_train_eng["AttritionFlag"] == 1, "SatisfactionIndex"].median()
    takeaway = (
        f"Takeaway (train split): Leavers sit below peers on relative pay ({inc_l:.2f} vs. {inc_s:.2f}) "
        f"and score lower on Satisfaction Index ({sat_l:.2f} vs. {sat_s:.2f})."
    )
    fig.suptitle(takeaway, y=0.015, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path = FIGURES_DIR / "04_engineered_features.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved engineered-features chart: {out_path}")


def validate_pipelines(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    print("\n" + "=" * 72)
    print("PHASE 2: PIPELINE & LEAKAGE VALIDATION")
    print("=" * 72)

    weighted_prep = build_weighted_preprocessor()
    X_train_w = weighted_prep.fit_transform(X_train)
    X_test_w = weighted_prep.transform(X_test)
    feature_names = get_weighted_feature_names(weighted_prep)

    assert np.isfinite(X_train_w).all(), "NaN or Inf found in X_train (weighted pipeline)."
    assert np.isfinite(X_test_w).all(), "NaN or Inf found in X_test (weighted pipeline)."
    assert X_train_w.shape[1] == X_test_w.shape[1] == len(feature_names)

    fe_step = weighted_prep.named_steps["features"]
    X_test_eng = fe_step.transform(X_test)
    expected_test_ratio = X_test["MonthlyIncome"] / X_test["JobRole"].map(
        fe_step.role_income_medians_
    ).fillna(fe_step.global_income_median_)
    assert np.allclose(
        X_test_eng["IncomeVsRoleMedian"].values,
        expected_test_ratio.values,
        atol=1e-9,
    ), "X_test transformation did not apply train-fitted role medians."

    smote_steps = build_smotenc_prefix_steps(random_state=RANDOM_STATE)
    smote_only_pipe = ImbPipeline(smote_steps[:-1])
    ohe_after_smote = smote_steps[-1][1]

    X_res_ord, y_res = smote_only_pipe.fit_resample(X_train, y_train)
    X_train_ord = smote_only_pipe.named_steps["scale_and_ordinal"].transform(
        smote_only_pipe.named_steps["features"].transform(X_train)
    )

    n_num = len(ALL_NUMERIC_COLS)
    cat_indices = list(range(n_num, n_num + len(CATEGORICAL_COLS)))
    for idx, col in zip(cat_indices, CATEGORICAL_COLS):
        orig_vals = set(np.unique(X_train_ord[:, idx]))
        res_vals = set(np.unique(X_res_ord[:, idx]))
        assert res_vals.issubset(orig_vals), (
            f"SMOTENC produced non-original category codes in {col}: {res_vals - orig_vals}"
        )

    X_res_ohe = ohe_after_smote.fit_transform(X_res_ord)
    X_test_ord = smote_only_pipe.named_steps["scale_and_ordinal"].transform(
        smote_only_pipe.named_steps["features"].transform(X_test)
    )
    X_test_smote_ohe = ohe_after_smote.transform(X_test_ord)

    assert np.isfinite(X_res_ohe).all(), "NaN or Inf found in SMOTENC X_train."
    assert np.isfinite(X_test_smote_ohe).all(), "NaN or Inf found in SMOTENC X_test."
    assert X_res_ohe.shape[1] == X_train_w.shape[1], (
        f"Column count mismatch: weighted={X_train_w.shape[1]}, smotenc={X_res_ohe.shape[1]}"
    )

    train_counts = np.bincount(y_train.values)
    res_counts = np.bincount(y_res)
    test_counts = np.bincount(y_test.values)

    print(f"Split sizes:                train={len(X_train):,}, test={len(X_test):,}")
    print(f"Train class counts (raw):   Stayed={train_counts[0]:,}, Left={train_counts[1]:,} ({train_counts[1]/len(y_train)*100:.2f}%)")
    print(f"Train counts after SMOTENC: Stayed={res_counts[0]:,}, Left={res_counts[1]:,} ({res_counts[1]/len(y_res)*100:.2f}%)")
    print(f"Test class counts (raw):    Stayed={test_counts[0]:,}, Left={test_counts[1]:,} ({test_counts[1]/len(y_test)*100:.2f}%)")
    print(f"Transformed feature count:  {X_train_w.shape[1]} (both pipelines match)")
    print("Checks passed: zero NaNs/Infs, train-only medians verified, valid SMOTENC categories.")


def save_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DATA_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DATA_DIR / "X_test.csv", index=False)
    y_train.to_frame(name=TARGET_COL).to_csv(PROCESSED_DATA_DIR / "y_train.csv", index=False)
    y_test.to_frame(name=TARGET_COL).to_csv(PROCESSED_DATA_DIR / "y_test.csv", index=False)
    print(f"\nSaved stratified splits to {PROCESSED_DATA_DIR}")


def main() -> None:
    X_train, X_test, y_train, y_test = load_and_split()
    X_train_eng = audit_train_quirks(X_train, y_train)
    plot_engineered_features(X_train_eng)
    validate_pipelines(X_train, X_test, y_train, y_test)
    save_splits(X_train, X_test, y_train, y_test)
    print("\nPHASE 2 COMPLETE.")


if __name__ == "__main__":
    main()