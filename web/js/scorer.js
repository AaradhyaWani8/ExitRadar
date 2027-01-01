/**
 * ExitRadar Client-Side Inference & Tree-Path Attribution Engine.
 * Zero external dependencies. Runs identically in browser ES modules and Node.js.
 */

export const FEATURE_LABELS = {
  OverTimeDisengagement: "Overtime x Low Satisfaction",
  OverTime: "Overtime Schedule",
  YearsPerCompany: "Avg. Years per Employer",
  StockOptionLevel: "Stock Option Level",
  IncomeVsRoleMedian: "Pay vs. Role Median",
  MonthlyIncome: "Monthly Income",
  Age: "Employee Age",
  DistanceFromHome: "Commute Distance",
  BusinessTravel: "Business Travel",
  SatisfactionIndex: "Overall Satisfaction Index",
  Department: "Department",
  JobRole: "Job Role",
  YearsWithCurrManager: "Years with Current Manager",
  YearsAtCompany: "Years at Company",
  TotalWorkingYears: "Total Career Experience",
  NumCompaniesWorked: "Prior Employers",
  JobInvolvement: "Job Involvement",
  JobSatisfaction: "Job Satisfaction",
  EnvironmentSatisfaction: "Environment Satisfaction",
  RelationshipSatisfaction: "Relationship Satisfaction",
  WorkLifeBalance: "Work-Life Balance",
  MaritalStatus: "Marital Status",
  YearsInCurrentRole: "Years in Current Role",
  YearsSinceLastPromotion: "Years Since Promotion",
  PromotionGapRatio: "Promotion Gap Ratio",
  TenureRatio: "Company Tenure Ratio",
  RoleTenureRatio: "Same-Role Tenure Ratio",
  JobLevel: "Job Level",
  PercentSalaryHike: "Last Salary Hike (%)",
  TrainingTimesLastYear: "Trainings Last Year",
  Education: "Education Level",
  EducationField: "Education Field",
  PerformanceRating: "Performance Rating",
  Gender: "Gender",
};

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function toNumber(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

export function engineerFeatures(rawInput, modelExport) {
  const d = modelExport.defaults;
  const row = {};

  for (const col of modelExport.base_numeric_cols) {
    row[col] = toNumber(rawInput[col], d[col]);
  }
  for (const col of modelExport.categorical_cols) {
    const v = rawInput[col];
    row[col] = v !== undefined && v !== null && String(v).trim() !== "" ? String(v).trim() : String(d[col]);
  }

  const fallbackMedian =
    modelExport.global_income_median > 0 ? modelExport.global_income_median : 1.0;
  const mappedMed = modelExport.role_income_medians[row.JobRole];
  const roleMedian =
    mappedMed !== undefined && mappedMed > 0 ? mappedMed : fallbackMedian;

  row.IncomeVsRoleMedian = row.MonthlyIncome / roleMedian;
  row.PromotionGapRatio = row.YearsSinceLastPromotion / (row.YearsAtCompany + 1.0);
  row.TenureRatio = row.YearsAtCompany / (row.TotalWorkingYears + 1.0);
  row.SatisfactionIndex =
    (row.JobSatisfaction +
      row.EnvironmentSatisfaction +
      row.RelationshipSatisfaction +
      row.WorkLifeBalance) /
    4.0;
  row.RoleTenureRatio = row.YearsInCurrentRole / (row.YearsAtCompany + 1.0);
  row.YearsPerCompany = row.TotalWorkingYears / (row.NumCompaniesWorked + 1.0);

  const otFlag = row.OverTime === "Yes" ? 1.0 : 0.0;
  row.OverTimeDisengagement = otFlag * (4.0 - row.SatisfactionIndex);

  return row;
}

export function encodeFeatures(engineered, modelExport) {
  const numCols = modelExport.all_numeric_cols;
  const means = modelExport.scaler_mean;
  const scales = modelExport.scaler_scale;
  const oheSchema = modelExport.ohe_schema;

  const vec = new Float64Array(modelExport.feature_names.length);
  let pos = 0;

  for (let i = 0; i < numCols.length; i += 1) {
    vec[pos] = (engineered[numCols[i]] - means[i]) / scales[i];
    pos += 1;
  }

  for (let k = 0; k < oheSchema.length; k += 1) {
    const spec = oheSchema[k];
    const actual = String(engineered[spec.column]);
    for (let j = 0; j < spec.kept.length; j += 1) {
      vec[pos] = actual === spec.kept[j] ? 1.0 : 0.0;
      pos += 1;
    }
  }

  return vec;
}

export function formatFeatureValue(feature, value) {
  if (feature === "MonthlyIncome") return `$${Math.round(Number(value)).toLocaleString("en-US")}`;
  if (feature === "IncomeVsRoleMedian") return `${Number(value).toFixed(2)}x peer`;
  if (feature === "YearsPerCompany") return `${Number(value).toFixed(1)} yrs`;
  if (feature === "SatisfactionIndex") return `${Number(value).toFixed(2)} / 4`;
  if (feature === "OverTimeDisengagement") return Number(value).toFixed(2);
  if (feature === "PromotionGapRatio" || feature === "TenureRatio" || feature === "RoleTenureRatio") {
    return `${(Number(value) * 100).toFixed(0)}%`;
  }
  if (feature === "DistanceFromHome") return `${Math.round(Number(value))} mi`;
  return String(value);
}

export function scoreEmployee(rawInput, modelExport) {
  const engineered = engineerFeatures(rawInput, modelExport);
  const vec = encodeFeatures(engineered, modelExport);
  const trees = modelExport.trees;
  const rawContribs = new Float64Array(vec.length);

  let rawLogOdds = modelExport.raw_offset;
  let baseLogOdds = modelExport.raw_offset;

  for (let t = 0; t < trees.length; t += 1) {
    const tree = trees[t];
    let idx = 0;
    const root = tree[0];
    baseLogOdds += root[0] === -1 ? root[1] : root[4];

    while (true) {
      const node = tree[idx];
      if (node[0] === -1) {
        rawLogOdds += node[1];
        break;
      }
      const featIdx = node[0];
      const nextIdx = vec[featIdx] <= node[1] ? node[2] : node[3];
      const nextNode = tree[nextIdx];
      const childVal = nextNode[0] === -1 ? nextNode[1] : nextNode[4];
      rawContribs[featIdx] += childVal - node[4];
      idx = nextIdx;
    }
  }

  const probability = sigmoid(rawLogOdds);
  const threshold = modelExport.threshold;
  const lowMax = modelExport.low_risk_max;
  const riskTier =
    probability >= threshold ? "High" : probability >= lowMax ? "Medium" : "Low";

  // Group encoded column contributions back to parent features (exact additivity preserved)
  const grouped = new Map();
  const parents = modelExport.feature_parents;
  for (let i = 0; i < rawContribs.length; i += 1) {
    const parent = parents[i];
    grouped.set(parent, (grouped.get(parent) || 0) + rawContribs[i]);
  }

  const contributions = [];
  let contribSum = 0;
  for (const [feature, delta] of grouped.entries()) {
    contribSum += delta;
    contributions.push({
      feature,
      label: FEATURE_LABELS[feature] || feature,
      rawValue: engineered[feature],
      displayValue: formatFeatureValue(feature, engineered[feature]),
      logOddsDelta: delta,
    });
  }
  contributions.sort((a, b) => Math.abs(b.logOddsDelta) - Math.abs(a.logOddsDelta));

  return {
    probability,
    rawLogOdds,
    baseLogOdds,
    additivityError: Math.abs(baseLogOdds + contribSum - rawLogOdds),
    riskTier,
    flagged: probability >= threshold,
    contributions,
    engineered,
  };
}

/**
 * Lightweight RFC-4180 CSV parser + batch workforce scorer (100% browser-local).
 */
export function parseCsvText(csvText) {
  const lines = csvText
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .filter((line) => line.trim().length > 0);
  if (lines.length < 2) return [];

  const splitLine = (line) => {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  };

  const headers = splitLine(lines[0]);
  const rows = [];
  for (let i = 1; i < lines.length; i += 1) {
    const values = splitLine(lines[i]);
    const obj = {};
    for (let c = 0; c < headers.length; c += 1) {
      obj[headers[c]] = values[c] !== undefined ? values[c] : "";
    }
    rows.push(obj);
  }
  return rows;
}

export function scoreBatch(rows, modelExport) {
  const results = rows.map((raw, idx) => {
    const scored = scoreEmployee(raw, modelExport);
    const topUp = scored.contributions.find((c) => c.logOddsDelta > 0) || scored.contributions[0];
    return {
      rowNum: idx + 1,
      employeeId: raw.EmployeeNumber || raw.EmployeeID || `EMP-${String(idx + 1).padStart(3, "0")}`,
      department: scored.engineered.Department,
      jobRole: scored.engineered.JobRole,
      overTime: scored.engineered.OverTime,
      monthlyIncome: scored.engineered.MonthlyIncome,
      yearsAtCompany: scored.engineered.YearsAtCompany,
      probability: scored.probability,
      riskTier: scored.riskTier,
      topDriver: topUp ? `${topUp.label} (${topUp.displayValue})` : "Balanced",
      features: scored.engineered,
    };
  });

  results.sort((a, b) => b.probability - a.probability);
  const counts = { High: 0, Medium: 0, Low: 0 };
  for (const r of results) counts[r.riskTier] += 1;

  return {
    total: results.length,
    counts,
    avgRisk: results.length
      ? results.reduce((s, r) => s + r.probability, 0) / results.length
      : 0,
    rows: results,
  };
}