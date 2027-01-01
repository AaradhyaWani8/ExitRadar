import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import REPORTS_DIR

NAVY = "#132036"
SLATE = "#334155"
MUTED = "#64748B"
CORAL = "#D95D39"
TEAL = "#1F8A7C"
BG_CARD = "#F8FAFC"
BORDER = "#CBD5E1"


def draw_card(ax, x, y, w, h, title, value, sub, val_color=NAVY):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=BG_CARD,
        edgecolor=BORDER,
        linewidth=0.9,
    )
    ax.add_patch(rect)
    ax.text(x + 0.014, y + h - 0.022, title.upper(), fontsize=7.2, fontweight="bold", color=MUTED, va="top")
    ax.text(x + 0.014, y + h * 0.44, value, fontsize=15.5, fontweight="bold", color=val_color, va="center")
    ax.text(x + 0.014, y + 0.016, sub, fontsize=7.0, color=SLATE, va="bottom")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "ExitRadar_Executive_Summary.pdf"

    fig = plt.figure(figsize=(8.27, 11.69), dpi=300)  # A4 portrait
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    header = FancyBboxPatch((0.04, 0.875), 0.92, 0.095, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor=NAVY, edgecolor="none")
    ax.add_patch(header)
    ax.text(0.062, 0.942, "ExitRadar — Employee Attrition Prediction & Retention Intelligence", fontsize=14.5, fontweight="bold", color="#FFFFFF", va="center")
    ax.text(0.062, 0.913, "End-to-End Leakage-Free LightGBM Pipeline, Exact TreeSHAP & Serverless Browser Inference", fontsize=8.8, color="#CBD5E1", va="center")
    ax.text(0.062, 0.890, "Author: Aaradhya Wani   |   Intern ID: CIS1079   |   Live: exitradar-web.vercel.app   |   GitHub: AaradhyaWani8/ExitRadar", fontsize=7.5, color="#FDBA74", va="center")

    # KPI Row
    kpis = [
        ("High vs. Low Risk", "5.9x", "46.2% vs. 7.8% actual exit rate", CORAL),
        ("Test Net Savings", "+$22,500", "+38.5% ROI (+$112.5k @ 1,470)", TEAL),
        ("OOF Selection PR-AUC", "0.6405", "LightGBM (Brier 0.0924, t*=0.33)", NAVY),
        ("Python-to-JS Parity", "6.94e-18", "300 trees verified on 20 test rows", TEAL),
    ]
    cw = 0.218
    gap = 0.016
    for i, (t, v, s, c) in enumerate(kpis):
        draw_card(ax, 0.04 + i * (cw + gap), 0.755, cw, 0.10, t, v, s, val_color=c)

    # Section 1: Problem & Feature Engineering
    ax.text(0.04, 0.732, "1. BUSINESS PROBLEM & LEAKAGE-FREE ENGINEERING", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.plot([0.04, 0.96], [0.724, 0.724], color=BORDER, linewidth=0.8)
    sec1 = (
        "• Dataset & Split: Synthetic IBM HR dataset (1,470 employees, 16.1% attrition, 5.2:1 imbalance) split 80/20 stratified\n"
        "  (train = 1,176, test = 294) before any fitting. Dropped 4 constant/ID columns and 3 synthetic pay-rate noise columns\n"
        "  (DailyRate, HourlyRate, MonthlyRate; <= 0.045 correlation with MonthlyIncome on train split).\n"
        "• Domain Features (53 encoded total): Added 7 train-fitted signals including IncomeVsRoleMedian, OverTimeDisengagement,\n"
        "  YearsPerCompany, SatisfactionIndex, PromotionGapRatio, TenureRatio, and RoleTenureRatio."
    )
    ax.text(0.04, 0.713, sec1, fontsize=8.0, color=SLATE, va="top", linespacing=1.42)

    # Section 2: Model Benchmark Table
    ax.text(0.04, 0.595, "2. FIVE-MODEL BENCHMARK & ZERO-LEAKAGE THRESHOLD TUNING", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.plot([0.04, 0.96], [0.587, 0.587], color=BORDER, linewidth=0.8)

    cols = ["Model", "OOF t*", "OOF PR-AUC", "OOF Brier", "Test Rec", "Test Prec", "Test PR-AUC", "Test Net"]
    col_x = [0.045, 0.255, 0.340, 0.455, 0.560, 0.655, 0.755, 0.875]
    y_row = 0.568
    ax.add_patch(FancyBboxPatch((0.04, y_row - 0.008), 0.92, 0.024, boxstyle="square,pad=0", facecolor="#E2E8F0", edgecolor="none"))
    for cx, name in zip(col_x, cols):
        ax.text(cx, y_row + 0.003, name, fontsize=7.5, fontweight="bold", color=NAVY, va="center")

    table_rows = [
        ("LightGBM (Selected)", "0.33", "0.6405", "0.0924", "38.3%", "46.2%", "0.495", "$22,500", True),
        ("XGBoost", "0.37", "0.6398", "0.0922", "34.0%", "44.4%", "0.493", "$18,000", False),
        ("LogReg (Weighted)", "0.74", "0.6335", "0.1500", "40.4%", "51.4%", "0.528", "$30,000", False),
        ("LogReg (SMOTENC)", "0.67", "0.6062", "0.1577", "51.1%", "55.8%", "0.564", "$43,500", False),
        ("Random Forest", "0.27", "0.5799", "0.1008", "51.1%", "43.6%", "0.446", "$25,500", False),
    ]
    for idx, r in enumerate(table_rows):
        yr = y_row - 0.026 * (idx + 1)
        if r[-1]:
            ax.add_patch(FancyBboxPatch((0.04, yr - 0.008), 0.92, 0.024, boxstyle="square,pad=0", facecolor="#FFF1EC", edgecolor="none"))
        for cx, val in zip(col_x, r[:-1]):
            ax.text(cx, yr + 0.003, val, fontsize=7.5, fontweight="bold" if r[-1] else "normal", color=CORAL if r[-1] and cx == 0.045 else SLATE, va="center")

    note_m = (
        "Selection Discipline: LightGBM led 5-fold Stratified OOF PR-AUC (0.6405, tightest CV std ±0.0338) and calibration (Brier 0.0924).\n"
        "LogReg (SMOTENC) scored higher on the 47-leaver test set; all 5 models are reported honestly without retroactive test-set model swapping."
    )
    ax.text(0.04, 0.422, note_m, fontsize=7.4, style="italic", color=MUTED, va="top", linespacing=1.35)

    # Section 3: Two-column SHAP + Financial Sensitivity
    ax.text(0.04, 0.372, "3. TOP GLOBAL DRIVERS (EXACT TREESHAP)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.plot([0.04, 0.48], [0.364, 0.364], color=BORDER, linewidth=0.8)
    drivers = [
        ("OverTimeDisengagement", 0.417, CORAL),
        ("YearsPerCompany", 0.367, TEAL),
        ("StockOptionLevel", 0.286, TEAL),
        ("IncomeVsRoleMedian", 0.227, CORAL),
        ("Age", 0.213, TEAL),
        ("MonthlyIncome", 0.184, TEAL),
    ]
    for idx, (fname, val, col) in enumerate(drivers):
        yb = 0.340 - idx * 0.027
        ax.text(0.04, yb, fname, fontsize=7.6, color=SLATE, va="center")
        bar_w = (val / 0.45) * 0.175
        ax.add_patch(FancyBboxPatch((0.235, yb - 0.007), bar_w, 0.014, boxstyle="round,pad=0,rounding_size=0.003", facecolor=col, edgecolor="none"))
        ax.text(0.235 + bar_w + 0.008, yb, f"{val:.3f}", fontsize=7.4, fontweight="bold", color=NAVY, va="center")

    ax.text(0.52, 0.372, "4. BUSINESS IMPACT SENSITIVITY (t* = 0.33)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.plot([0.52, 0.96], [0.364, 0.364], color=BORDER, linewidth=0.8)
    roi_text = (
        "Formula: (Replace × 18 TP × SaveRate) − (Action × 39 Flagged)\n\n"
        "• Conservative ($12k / $2.0k / 20%):  -$34,800 test  (-44.6% ROI)\n"
        "• Base Case    ($15k / $1.5k / 30%):  +$22,500 test  (+38.5% ROI)\n"
        "• Optimistic   ($20k / $1.5k / 40%):  +$85,500 test (+146.2% ROI)\n\n"
        "Operational Takeaway: Prioritize low-cost, high-leverage actions\n"
        "(overtime caps, stay interviews, peer-pay reviews) over cash payouts."
    )
    ax.text(0.52, 0.352, roi_text, fontsize=7.6, color=SLATE, va="top", linespacing=1.42)

    # Section 5: Architecture, Fairness & Ethics
    ax.text(0.04, 0.165, "5. SERVERLESS DEPLOYMENT, FAIRNESS AUDIT & ETHICS GUARDRAIL", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.plot([0.04, 0.96], [0.157, 0.157], color=BORDER, linewidth=0.8)
    sec5 = (
        "• Serverless Architecture: Exported all 300 LightGBM trees (5,576 nodes) + scaler/OHE schema to 218.8 KB static JSON. Browser ES modules\n"
        "  deliver <1 ms single-employee scoring, live What-If retention simulation, and private client-side Batch CSV Triage on Vercel Edge CDN.\n"
        "• Fairness Findings: Well-calibrated for ages 18–39, but under-predicts age 50+ (n=34, 8 leavers: 23.5% actual vs. 10.1% pred) and shows mild\n"
        "  gender flag disparity (Female 17.2% vs. Male 10.7%). Production releases must drop protected features and re-audit calibration.\n"
        "• Mandatory Ethics Guardrail: Synthetic dataset; scores are strictly for supportive HR intervention — never punitive action or dismissal."
    )
    ax.text(0.04, 0.146, sec5, fontsize=7.8, color=SLATE, va="top", linespacing=1.42)

    # Footer
    ax.plot([0.04, 0.96], [0.036, 0.036], color=BORDER, linewidth=0.7)
    ax.text(0.04, 0.022, "ExitRadar Executive Summary  |  Aaradhya Wani (CIS1079)", fontsize=7.2, color=MUTED)
    ax.text(0.96, 0.022, "[linkedin.com/in/waniaaradhya](https://linkedin.com/in/waniaaradhya)  |  exitradar-web.vercel.app", fontsize=7.2, color=MUTED, ha="right")

    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Saved one-page executive summary: {out_path}")


if __name__ == "__main__":
    main()