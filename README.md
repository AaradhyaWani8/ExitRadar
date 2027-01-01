# ExitRadar — Employee Attrition Prediction & Retention Intelligence

[![Vercel Live App](https://img.shields.io/badge/Vercel-Live%20App-000000?logo=vercel&logoColor=white)](https://exitradar-web.vercel.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines%20%7C%20CV-F7931E?logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-300%20Trees-2FB3A3)
![SHAP](https://img.shields.io/badge/SHAP-TreeSHAP-E36B44)
![JavaScript](https://img.shields.io/badge/JavaScript-Browser%20ML-F7DF1E?logo=javascript&logoColor=black)
![Intern ID](https://img.shields.io/badge/Intern%20ID-CIS1079-132036)

**Author:** Aaradhya Wani | **Intern ID:** `CIS1079`  
**Live Application:** [https://exitradar-web.vercel.app/](https://exitradar-web.vercel.app/)  
**Repository:** [https://github.com/AaradhyaWani8/ExitRadar](https://github.com/AaradhyaWani8/ExitRadar)  
**LinkedIn:** [https://www.linkedin.com/in/waniaaradhya/](https://www.linkedin.com/in/waniaaradhya/)

> **Data & Ethics Notice:** Built on the synthetic IBM HR Analytics dataset (`1,470` records, `16.1%` attrition). ExitRadar is strictly a **supportive decision-support system** for proactive retention outreach, workload relief, and compensation reviews. Risk scores must **never** be used for punitive actions, demotions, withholding opportunities, or termination.

---

## Executive Summary

ExitRadar is an end-to-end HR attrition prediction pipeline and **serverless browser-native web application**. It pairs a leakage-free 300-tree **LightGBM** model with exact **TreeSHAP** explainability, a cost-grounded decision threshold (`t* = 0.33`), a demographic fairness audit, and a zero-dependency JavaScript inference engine verified to **machine precision** against Python.

| Headline Metric | Value | Context |
| :--- | :---: | :--- |
| **Risk Tier Separation** | **5.9x** | High Risk (`46.2%` actual exit rate) vs. Low Risk (`7.8%`) on held-out test (`n = 294`) |
| **Top-Cohort Capture** | **63.8%** | Top `25.9%` of staff (Medium + High tiers) capture `30 / 47` held-out departures |
| **Selected Model (OOF CV)** | **LightGBM** | OOF PR-AUC `0.6405` (CV `0.6504 ± 0.0338`), OOF Brier `0.0924`, locked `t* = 0.33` |
| **Estimated Net Savings (Base)** | **+$22,500** | Held-out test (`n = 294`, `+38.5% ROI`); `+$112,500` illustratively scaled to `1,470` staff |
| **Python-to-Browser Parity** | **6.94e-18** | Max `|JS_prob - Py_prob|` across 20 stratified held-out test rows |
| **TreeSHAP Additivity Error** | **1.44e-15** | Exact log-odds reconstruction verified across all `294` test rows |

---

## Live Product Capabilities

Explore the deployed application at **[exitradar-web.vercel.app](https://exitradar-web.vercel.app/)**:

* **Cross-Filtered Workforce EDA:** Slice all `1,470` employee records live by Department, Job Role, and Overtime schedule with instant SVG chart recalculations.
* **Real-Time Attrition Simulator (< 1 ms Inference):** Adjust role, income, overtime, tenure, equity, and sentiment controls to score exit probability directly in the browser via flat LightGBM tree arrays (`218.8 KB` raw JSON, zero backend calls).
* **"Why This Score" & "What If HR Intervenes?":** Inspect exact additive tree-path log-odds drivers per employee and simulate combined retention levers (eliminating overtime, `+15%` pay alignment, granting Level 1 equity, lifting satisfaction) before spending budget.
* **Private Batch CSV Workforce Triage:** Drop an HR CSV locally in the browser (zero data leaves the client), rank staff by exit risk, filter by tier, click any row to inspect it in the simulator, and export a scored CSV.
* **Interactive ROI Calculator & Fairness Audit:** Stress-test replacement cost, action cost, and retention success assumptions, and audit subgroup calibration across Gender and Age brackets.

---

## Methodology & Key Findings

### 1. Data Audit & Leakage-Free Feature Engineering (`Phases 1–2`)
* **Stratified split first:** Frozen 80/20 split (`train = 1,176` at `16.16%` attrition; `test = 294` at `15.99%`) executed before fitting any transformer.
* **Noise removal (train-only audit):** Dropped 4 constant/ID columns (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`) plus 3 synthetic pay-rate noise columns (`DailyRate`, `HourlyRate`, `MonthlyRate`) after confirming near-zero correlation with both `MonthlyIncome` (`<= 0.045`) and `Attrition`.
* **7 engineered domain features** fitted strictly on training data (`53` total encoded features):
  * `IncomeVsRoleMedian` (salary divided by train-fitted `JobRole` median)
  * `OverTimeDisengagement` (`1(OverTime == "Yes") * (4 - SatisfactionIndex)`)
  * `YearsPerCompany` (`TotalWorkingYears / (NumCompaniesWorked + 1)`)
  * `SatisfactionIndex` (mean of Job, Environment, Relationship Satisfaction, and WorkLifeBalance)
  * `PromotionGapRatio`, `TenureRatio`, and `RoleTenureRatio`

### 2. Five-Model Benchmark & OOF Threshold Optimization (`Phase 3`)
All 5 pipelines were tuned via **5-fold Stratified Cross-Validation** optimizing **`average_precision` (PR-AUC)**. Decision thresholds `t*` were selected strictly on **out-of-fold (OOF)** probabilities using net expected retention value (`$15,000` replacement cost, `$1,500` action cost, `30%` save rate → `33.3%` break-even probability), then evaluated once on `X_test`.

| Model | OOF `t*` | OOF PR-AUC | OOF Brier | Test Recall | Test Precision | Test F1 | Test PR-AUC | Test ROC-AUC | Test Net Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Selected)** | **0.33** | **0.6405** | **0.0924** | 38.3% | 46.2% | 0.419 | 0.495 | 0.790 | $22,500 |
| XGBoost | 0.37 | 0.6398 | 0.0922 | 34.0% | 44.4% | 0.386 | 0.493 | 0.780 | $18,000 |
| LogReg (Weighted) | 0.74 | 0.6335 | 0.1500 | 40.4% | 51.4% | 0.452 | 0.528 | 0.802 | $30,000 |
| LogReg (SMOTENC) | 0.67 | 0.6062 | 0.1577 | 51.1% | 55.8% | 0.533 | 0.564 | 0.803 | $43,500 |
| Random Forest | 0.27 | 0.5799 | 0.1008 | 51.1% | 43.6% | 0.471 | 0.446 | 0.794 | $25,500 |

* **Selection discipline:** LightGBM ranked #1 on OOF PR-AUC with the tightest fold variance (`±0.0338`), calibrated probabilities (`Brier = 0.0924`), and exact TreeSHAP support. On the small 47-leaver test set, `LogReg (SMOTENC)` generalized higher (`0.564` vs. `0.495` PR-AUC); all 5 models are reported transparently without retroactive test-set model swapping.
* **Threshold impact (`t = 0.50` vs. `t* = 0.33`):** Lowering the cutoff from `0.50` (`TP=13, FN=34`) to `0.33` (`TP=18, FN=29`) lifts held-out recall from `27.7%` to `38.3%` (`+10.6 pp`) while keeping HR outreach focused on `13.3%` of staff (`39 / 294`).

### 3. Explainability, Risk Tiers & Business Impact (`Phase 4`)
* **Top Global Drivers (Grouped Mean |SHAP|, Held-Out Test):**
  1. `OverTimeDisengagement` (`0.417`) — overtime paired with low engagement is the sharpest exit trigger.
  2. `YearsPerCompany` (`0.367`) — shorter average employer tenure signals elevated flight risk.
  3. `StockOptionLevel` (`0.286`) — Level 0 equity carries markedly higher churn than Level 1–2.
  4. `IncomeVsRoleMedian` (`0.227`), `Age` (`0.213`), and `MonthlyIncome` (`0.184`).
* **Held-Out Risk Tier Calibration (`n = 294`):**
  * **Low (`< 18%`):** `218` staff (`74.2%`) → `7.8%` actual attrition (`17` leavers)
  * **Medium (`18%–33%`):** `37` staff (`12.6%`) → `32.4%` actual attrition (`12` leavers)
  * **High (`>= 33%`):** `39` staff (`13.3%`) → `46.2%` actual attrition (`18` leavers)
* **Business Impact Sensitivity** (`Net = Replace × 18 TP × SaveRate − Action × 39 Flagged`):

| Scenario | Replace Cost | Action Cost | Save Rate | Test Net (`n = 294`) | ROI | Illustrative Full Org (`n = 1,470`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Conservative | $12,000 | $2,000 | 20% | -$34,800 | -44.6% | -$174,000 |
| **Base (Phase 3)** | **$15,000** | **$1,500** | **30%** | **+$22,500** | **+38.5%** | **+$112,500** |
| Optimistic | $20,000 | $1,500 | 40% | +$85,500 | +146.2% | +$427,500 |

### 4. Fairness Audit & Limitations
* **Gender (`n = 294`, `t* = 0.33`):** Female employees showed `13.8%` actual attrition vs. `17.2%` flag rate (`56.3%` recall); Male employees showed `17.4%` actual attrition vs. `10.7%` flag rate (`29.0%` recall; Disparate Impact Ratio `0.619`), while precision stayed balanced (`45.0%` vs. `47.4%`).
* **Age Groups:** Well-calibrated for ages `18–29` (`25.0%` actual vs. `26.3%` mean predicted) and `30–39` (`11.2%` vs. `12.3%`), but under-predicts **`50+`** (`n = 34`, `8` leavers: `23.5%` actual vs. `10.1%` predicted, likely late-career/retirement exits).
* **Production governance:** Drop protected attributes (`Gender`, `Age`) from production feature sets, retrain on real multi-year HRIS data, and audit subgroup calibration on every release cycle.

---

## Repository Structure

```text
ExitRadar/
├── data/
│   ├── raw/                        # IBM HR CSV (gitignored)
│   └── processed/                  # Frozen stratified train/test splits (gitignored)
├── models/                         # Serialized final_model.joblib (gitignored)
├── reports/
│   ├── figures/                    # 10 audit & diagnostic PNG figures
│   ├── phase3_model_results.json   # 5-model OOF & Test benchmark metrics
│   ├── phase4_explainability_results.json
│   └── ExitRadar_Executive_Summary.pdf
├── src/
│   ├── config.py                   # Centralized paths & seed (RANDOM_STATE = 42)
│   ├── features.py                 # Leakage-free FeatureEngineer & pipelines
│   ├── phase1_audit_eda.py         # Data audit & EDA charts
│   ├── phase2_features_preprocess.py
│   ├── phase3_modeling.py          # 5-model CV, OOF threshold tuning, test eval
│   ├── phase4_explainability.py    # Exact TreeSHAP, fairness, ROI & playbook
│   ├── phase5_export_web_data.py   # LightGBM JSON tree exporter & web payload
│   └── phase6_executive_pdf.py     # One-page executive PDF generator
├── tests/
│   └── verify_js_parity.mjs        # 20-row Python-vs-JS inference parity test
├── web/                            # Static Vercel root directory
│   ├── index.html
│   ├── css/styles.css
│   ├── js/{scorer.js, charts.js, app.js}
│   └── data/{model_export.json, dashboard_data.json, parity_samples.json}
└── requirements.txt
```

---

## Local Reproduction

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Place WA_Fn-UseC_-HR-Employee-Attrition.csv in data/raw/ and run Phases 1-6
python -m src.phase1_audit_eda
python -m src.phase2_features_preprocess
python -m src.phase3_modeling
python -m src.phase4_explainability
python -m src.phase5_export_web_data
python -m src.phase6_executive_pdf

# 3. Verify bit-exact Python-vs-JavaScript model parity (requires Node.js 18+)
node tests/verify_js_parity.mjs

# 4. Serve the ExitRadar web app locally
python -m http.server 8000 --directory web
```
