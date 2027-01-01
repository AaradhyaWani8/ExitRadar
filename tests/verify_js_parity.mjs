import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { scoreEmployee } from "../web/js/scorer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");

const modelExport = JSON.parse(
  fs.readFileSync(path.join(root, "web", "data", "model_export.json"), "utf-8")
);
const samples = JSON.parse(
  fs.readFileSync(path.join(root, "web", "data", "parity_samples.json"), "utf-8")
);

console.log("=".repeat(78));
console.log("EXITRADAR PYTHON-VS-JAVASCRIPT 20-ROW PARITY VERIFICATION");
console.log("=".repeat(78));
console.log(
  "Sample | TestRow | Python Prob |   JS Prob   |  Abs Diff   | Additivity  | Tier"
);
console.log("-".repeat(78));

let maxProbDiff = 0;
let maxAddDiff = 0;

for (const s of samples) {
  const res = scoreEmployee(s.features, modelExport);
  const diff = Math.abs(res.probability - s.python_prob);
  maxProbDiff = Math.max(maxProbDiff, diff);
  maxAddDiff = Math.max(maxAddDiff, res.additivityError);

  console.log(
    `${String(s.sample_id).padStart(6)} | ` +
      `${String(s.test_row_index).padStart(7)} | ` +
      `${s.python_prob.toFixed(9)} | ` +
      `${res.probability.toFixed(9)} | ` +
      `${diff.toExponential(2).padStart(11)} | ` +
      `${res.additivityError.toExponential(2).padStart(11)} | ` +
      `${res.riskTier}`
  );
}

console.log("-".repeat(78));
console.log(`Rows verified:             ${samples.length}`);
console.log(`Max |JS_prob - Py_prob|:   ${maxProbDiff.toExponential(3)}`);
console.log(`Max attribution add. err:  ${maxAddDiff.toExponential(3)}`);

if (maxProbDiff >= 1e-6 || maxAddDiff >= 1e-6) {
  console.error("PARITY TEST FAILED: Tolerance exceeded.");
  process.exit(1);
}

console.log("PARITY TEST PASSED: Browser JS scorer matches Python LightGBM identically.");