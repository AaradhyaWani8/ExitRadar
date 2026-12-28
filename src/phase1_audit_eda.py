from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, KNOWN_DROP_COLS, RAW_DATA_PATH, TARGET_COL

INK_BG = "#FFFFFF"
NAVY = "#1B2A4A"
CORAL = "#D95D39"
TEAL = "#2A9D8F"
MUTED = "#6B7280"


def load_raw_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the IBM HR Attrition CSV there "
            "or update RAW_DATA_FILENAME in src/config.py."
        )
    df = pd.read_csv(path)
    assert len(df) > 0, "Loaded dataframe is empty."
    assert TARGET_COL in df.columns, f"Target column '{TARGET_COL}' not found."
    return df


def run_data_audit(df: pd.DataFrame) -> dict:
    print("=" * 72)
    print("PHASE 1: DATA AUDIT")
    print("=" * 72)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    dtype_counts = df.dtypes.value_counts()
    print("\nColumn dtypes:")
    for dt, count in dtype_counts.items():
        print(f"  {str(dt):<12}: {count}")

    total_missing = int(df.isna().sum().sum())
    print(f"\nTotal missing values: {total_missing}")
    if total_missing > 0:
        missing_cols = df.isna().sum()
        print(missing_cols[missing_cols > 0].to_string())

    dup_rows = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {dup_rows}")

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    id_cols = [
        c
        for c in df.columns
        if df[c].nunique(dropna=False) == len(df)
        and pd.api.types.is_integer_dtype(df[c])
    ]
    recommended_drops = sorted(set(constant_cols + id_cols + [c for c in KNOWN_DROP_COLS if c in df.columns]))

    print(f"\nConstant columns (zero variance): {constant_cols}")
    print(f"Unique integer ID columns:        {id_cols}")
    print(f"Recommended columns to drop:      {recommended_drops}")

    target_vals = set(df[TARGET_COL].dropna().unique())
    assert target_vals.issubset({"Yes", "No"}), f"Unexpected target values: {target_vals}"

    counts = df[TARGET_COL].value_counts()
    pcts = df[TARGET_COL].value_counts(normalize=True) * 100
    print("\nClass distribution (Attrition):")
    for label in counts.index:
        print(f"  {label:<4}: {counts[label]:>5,} ({pcts[label]:5.2f}%)")

    imbalance_ratio = counts.get("No", 0) / max(counts.get("Yes", 1), 1)
    print(f"Majority-to-minority ratio: {imbalance_ratio:.2f}:1")

    return {
        "recommended_drops": recommended_drops,
        "attrition_rate": float(pcts.get("Yes", 0.0)),
    }


def run_focused_eda(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    data["AttritionFlag"] = (data[TARGET_COL] == "Yes").astype(int)
    overall_rate = data["AttritionFlag"].mean() * 100

    print("\n" + "=" * 72)
    print("PHASE 1: FOCUSED EDA SUMMARY")
    print("=" * 72)

    # 1. OverTime & JobRole
    ot_summary = data.groupby("OverTime")["AttritionFlag"].agg(["count", "mean"])
    ot_summary["rate_pct"] = ot_summary["mean"] * 100
    print("\nAttrition by OverTime:")
    print(ot_summary[["count", "rate_pct"]].round(2).to_string())

    role_summary = (
        data.groupby("JobRole")["AttritionFlag"]
        .agg(["count", "mean"])
        .assign(rate_pct=lambda x: x["mean"] * 100)
        .sort_values("rate_pct", ascending=False)
    )
    print("\nAttrition by JobRole:")
    print(role_summary[["count", "rate_pct"]].round(2).to_string())

    # Chart 1: OverTime & JobRole
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.7]})
    fig.patch.set_facecolor(INK_BG)

    ot_order = ["No", "Yes"]
    ot_rates = [ot_summary.loc[k, "rate_pct"] for k in ot_order]
    bars = axes[0].bar(ot_order, ot_rates, color=[TEAL, CORAL], width=0.5)
    axes[0].axhline(overall_rate, color=MUTED, linestyle="--", linewidth=1, label=f"Overall ({overall_rate:.1f}%)")
    for bar, val in zip(bars, ot_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[0].set_title("Attrition Rate by OverTime Status", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Works OverTime")
    axes[0].set_ylabel("Attrition Rate (%)")
    axes[0].set_ylim(0, max(ot_rates) + 8)
    axes[0].legend(frameon=False)

    role_plot = role_summary.sort_values("rate_pct", ascending=True)
    bar_colors = [CORAL if v > overall_rate else TEAL for v in role_plot["rate_pct"]]
    axes[1].barh(role_plot.index, role_plot["rate_pct"], color=bar_colors)
    axes[1].axvline(overall_rate, color=MUTED, linestyle="--", linewidth=1)
    for idx, val in enumerate(role_plot["rate_pct"]):
        axes[1].text(val + 0.6, idx, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].set_title("Attrition Rate by Job Role", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Attrition Rate (%)")
    axes[1].set_ylabel("Job Role")
    axes[1].set_xlim(0, role_plot["rate_pct"].max() + 8)

    top_role = role_summary.index[0]
    top_role_rate = role_summary.iloc[0]["rate_pct"]
    ot_yes = ot_summary.loc["Yes", "rate_pct"]
    ot_no = ot_summary.loc["No", "rate_pct"]
    takeaway_1 = (
        f"Takeaway: OverTime staff leave at {ot_yes:.1f}% vs. {ot_no:.1f}% for non-overtime; "
        f"{top_role} has the highest role attrition at {top_role_rate:.1f}%."
    )
    fig.suptitle(takeaway_1, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    p1 = FIGURES_DIR / "01_eda_overtime_and_role.png"
    plt.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. JobSatisfaction & WorkLifeBalance
    js_summary = data.groupby("JobSatisfaction")["AttritionFlag"].mean() * 100
    wlb_summary = data.groupby("WorkLifeBalance")["AttritionFlag"].mean() * 100

    print("\nAttrition by JobSatisfaction (1=Low to 4=Very High):")
    print(js_summary.round(2).to_string())
    print("\nAttrition by WorkLifeBalance (1=Bad to 4=Best):")
    print(wlb_summary.round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    js_labels = ["1 (Low)", "2 (Medium)", "3 (High)", "4 (Very High)"]
    wlb_labels = ["1 (Bad)", "2 (Good)", "3 (Better)", "4 (Best)"]

    for ax, series, labels, title, xlabel in [
        (axes[0], js_summary, js_labels, "Attrition Rate by Job Satisfaction", "Job Satisfaction Level"),
        (axes[1], wlb_summary, wlb_labels, "Attrition Rate by Work-Life Balance", "Work-Life Balance Rating"),
    ]:
        vals = [series.get(i, 0.0) for i in [1, 2, 3, 4]]
        colors = [CORAL if v > overall_rate else TEAL for v in vals]
        bars = ax.bar(labels, vals, color=colors, width=0.55)
        ax.axhline(overall_rate, color=MUTED, linestyle="--", linewidth=1, label=f"Overall ({overall_rate:.1f}%)")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Attrition Rate (%)")
        ax.set_ylim(0, max(vals) + 8)
        ax.legend(frameon=False)

    takeaway_2 = (
        f"Takeaway: Lowest Job Satisfaction ({js_summary.get(1, 0):.1f}%) and worst Work-Life Balance "
        f"({wlb_summary.get(1, 0):.1f}%) exhibit the sharpest attrition spikes."
    )
    fig.suptitle(takeaway_2, y=0.02, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    p2 = FIGURES_DIR / "02_eda_satisfaction_and_wlb.png"
    plt.savefig(p2, dpi=180)
    plt.close(fig)

    # 3. Numeric Drivers: Income, Tenure, Promotion Gap, Distance
    num_cols = [
        ("MonthlyIncome", "Monthly Income (USD)"),
        ("YearsAtCompany", "Years at Company"),
        ("YearsSinceLastPromotion", "Years Since Last Promotion"),
        ("DistanceFromHome", "Distance From Home (Miles)"),
    ]

    print("\nMedian numeric metrics (Stayed vs. Left):")
    med_rows = []
    for col, _ in num_cols:
        stayed_med = data.loc[data["AttritionFlag"] == 0, col].median()
        left_med = data.loc[data["AttritionFlag"] == 1, col].median()
        med_rows.append({"Feature": col, "Stayed_Median": stayed_med, "Left_Median": left_med})
    med_df = pd.DataFrame(med_rows)
    print(med_df.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    axes_flat = axes.flatten()
    for ax, (col, label) in zip(axes_flat, num_cols):
        stayed_vals = data.loc[data["AttritionFlag"] == 0, col].dropna()
        left_vals = data.loc[data["AttritionFlag"] == 1, col].dropna()
        bp = ax.boxplot([stayed_vals, left_vals], showfliers=False, patch_artist=True, widths=0.45)
        bp["boxes"][0].set_facecolor(TEAL)
        bp["boxes"][1].set_facecolor(CORAL)
        for median in bp["medians"]:
            median.set_color("#111827")
            median.set_linewidth(2)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Stayed (med: {stayed_vals.median():.0f})", f"Left (med: {left_vals.median():.0f})"])
        ax.set_title(f"{label} by Attrition", fontsize=11, fontweight="bold", color=NAVY)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)

    inc_stayed = data.loc[data["AttritionFlag"] == 0, "MonthlyIncome"].median()
    inc_left = data.loc[data["AttritionFlag"] == 1, "MonthlyIncome"].median()
    ten_stayed = data.loc[data["AttritionFlag"] == 0, "YearsAtCompany"].median()
    ten_left = data.loc[data["AttritionFlag"] == 1, "YearsAtCompany"].median()
    takeaway_3 = (
        f"Takeaway: Leavers earn less (median {inc_left:,.0f} vs. {inc_stayed:,.0f}) and have shorter tenure "
        f"(median {ten_left:.0f} vs. {ten_stayed:.0f} years) than employees who stay."
    )
    fig.suptitle(takeaway_3, y=0.015, fontsize=9.5, style="italic", color=NAVY)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    p3 = FIGURES_DIR / "03_eda_numeric_drivers.png"
    plt.savefig(p3, dpi=180)
    plt.close(fig)

    print(f"\nSaved charts:\n  - {p1}\n  - {p2}\n  - {p3}")


def main() -> None:
    df = load_raw_data(RAW_DATA_PATH)
    run_data_audit(df)
    run_focused_eda(df)
    print("\nPHASE 1 COMPLETE.")


if __name__ == "__main__":
    main()