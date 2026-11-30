const pptxgen = require("pptxgenjs");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");
const ROOT = "/home/claude/proj/Employee_Attrition_Analytics_Platform";
const S = JSON.parse(fs.readFileSync(`${ROOT}/docs/analytics_summary.json`));
const M = JSON.parse(fs.readFileSync(`${ROOT}/models/model_metrics.json`));
const bz = S.business, rb = Object.fromEntries(S.risk_bands.map(r => [r.risk, r]));
const pct = (v, d = 0) => (v * 100).toFixed(d) + "%", money = (v) => Math.round(v).toLocaleString("en-US");

const THEME = { name: "HR Insight", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1D2433", lt1: "FFFFFF", dk2: "14213D", lt2: "F2F5F8", accent1: "1F8A8A", accent2: "E2A21B", accent3: "C8443F",
            accent4: "2E8B57", accent5: "2F5FB3", accent6: "7B62B3", hlink: "1F8A8A", folHlink: "7B62B3" } };
const HEX = { navy: "14213D", teal: "1F8A8A", amber: "E2A21B", red: "C8443F", green: "2E8B57", blue: "2F5FB3", purple: "7B62B3", ink: "1D2433", muted: "5B6577", grid: "DDE3EA" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Employee Attrition Analytics Platform - Executive Presentation";
pres.author = "HR Analytics Student";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: HEX.navy }, objects: [] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" },
  objects: [{ text: { text: "Employee Attrition Analytics Platform", options: { x: 0.5, y: 5.25, w: 5, h: 0.25, fontSize: 10, color: HEX.muted, margin: 0, isTextBox: true } } }],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 10, color: HEX.muted, align: "right" } });
const T = (s, text) => s.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.8, fontFace: "Cambria", fontSize: 27, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
const card = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08 });
const txt = (s, text, o) => s.addText(text, Object.assign({ fontFace: "Calibri", fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true }, o));
const chartBase = { catAxisLabelColor: "5B6577", valAxisLabelColor: "5B6577", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: "1D2433", showLegend: false, titleFontFace: "+mn-lt" };

// ---------------------------------------------------------------- 1 title
let s = pres.addSlide({ masterName: "TITLE_DARK" });
txt(s, "EXECUTIVE BRIEFING", { x: 0.7, y: 1.1, w: 6, h: 0.3, fontSize: 13, color: C.accent2, bold: true, charSpacing: 3 });
txt(s, "Employee Attrition Analytics Platform", { x: 0.7, y: 1.5, w: 6.2, h: 1.5, fontFace: "Cambria", fontSize: 38, bold: true, color: C.background1 });
txt(s, "From risk scores to retention action", { x: 0.7, y: 3.15, w: 6, h: 0.5, fontSize: 20, color: "B8C3DD" });
txt(s, "Synthetic demonstration data  ·  results reproducible from the project repository", { x: 0.7, y: 4.7, w: 7, h: 0.3, fontSize: 12, color: "8E9BB8" });
s.addShape(pres.shapes.OVAL, { x: 7.35, y: 1.35, w: 2.3, h: 2.3, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 } });
txt(s, [{ text: pct(S.attrition_rate, 1), options: { fontSize: 40, bold: true, fontFace: "Cambria", breakLine: true } }, { text: "of employees left", options: { fontSize: 14 } }],
  { x: 7.35, y: 1.95, w: 2.3, h: 1.2, color: C.background1, align: "center" });
s.addNotes("Opening: this briefing covers the business problem, what the analytics found, what we recommend and what it could be worth. All data is synthetic; the method is what transfers to real HR data.");

// ---------------------------------------------------------------- 2 problem
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Attrition is costly, and today it surprises us");
const stats = [[String(S.leavers), "employees left, out of " + S.headcount.toLocaleString("en-US"), C.accent3], [pct(S.attrition_rate, 1), "attrition rate; 88% retention", C.accent1], [(bz.total_attrition_cost / 1e6).toFixed(1) + "M", "estimated annual cost at 50% of salary per leaver", C.accent2]];
stats.forEach((st, i) => { const x = 0.5 + i * 3.05; card(s, x, 1.35, 2.85, 1.9);
  txt(s, st[0], { x: x + 0.2, y: 1.5, w: 2.45, h: 0.8, fontFace: "Cambria", fontSize: 40, bold: true, color: st[2] });
  txt(s, st[1], { x: x + 0.2, y: 2.4, w: 2.45, h: 0.75, fontSize: 14, color: C.text1 }); });
txt(s, [{ text: "The questions HR leadership asked", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } },
  { text: "Who is most likely to leave, and how sure can we be?", options: { bullet: true, breakLine: true } },
  { text: "What drives it, and which levers could HR actually pull?", options: { bullet: true, breakLine: true } },
  { text: "Can this run as a governed, automatically refreshed service?", options: { bullet: true } }],
  { x: 0.5, y: 3.6, w: 9, h: 1.4, paraSpaceAfter: 6 });
s.addNotes("Cost assumes replacing a leaver costs half of annual salary. That is an assumption, not a measurement; the impact slide shows how sensitive the business case is to it.");

// ---------------------------------------------------------------- 3 workflow
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "HR analytics workflow: raw data to action");
const steps = [["1", "Prepare", "Clean duplicates, gaps, outliers; add 10 HR features", C.accent1], ["2", "Compare", "12 models: classical, neural, Bayesian, discriminant", C.accent5],
  ["3", "Score", "Probability of leaving and Low / Medium / High band", C.accent6], ["4", "Deploy", "REST API; Watson ML deployment and retraining jobs", C.accent2], ["5", "Act", "Dashboard and watch-list for HR partners", C.accent3]];
steps.forEach((st, i) => { const x = 0.5 + i * 1.82;
  s.addShape(pres.shapes.OVAL, { x: x + 0.55, y: 1.45, w: 0.65, h: 0.65, fill: { color: st[3] }, line: { color: st[3], width: 0 } });
  txt(s, st[0], { x: x + 0.55, y: 1.45, w: 0.65, h: 0.65, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", fontFace: "Cambria" });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.3, y: 1.775, w: 1.15, h: 0, line: { color: HEX.grid, width: 2 } });
  txt(s, st[1], { x, y: 2.3, w: 1.75, h: 0.4, fontSize: 18, bold: true, color: C.text2, align: "center", fontFace: "Cambria" });
  txt(s, st[2], { x: x + 0.05, y: 2.75, w: 1.65, h: 1.3, fontSize: 14, align: "center" }); });
card(s, 0.5, 4.2, 9, 0.8);
txt(s, [{ text: "Built to avoid false confidence: ", options: { bold: true } }, { text: "every score is out-of-fold, so the model never saw the employee it scores; preprocessing is refitted inside each validation fold." }],
  { x: 0.7, y: 4.35, w: 8.6, h: 0.55, fontSize: 14, valign: "middle" });
s.addNotes("Emphasise the leakage control: reported performance is what we would expect on unseen employees.");

// ---------------------------------------------------------------- 4 insights
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Workload and early-career roles drive exits");
const seg = S.segments;
const married = (seg.MaritalStatus.Married + seg.MaritalStatus.Divorced) / 2;
const labels = ["Overtime", "No overtime", "Frequent travel", "No travel", "Single", "Married / divorced", "Job level 1", "Job level 3"];
const vals = [seg.OverTime.Yes, seg.OverTime.No, seg.BusinessTravel.Travel_Frequently, seg.BusinessTravel["Non-Travel"], seg.MaritalStatus.Single, +married.toFixed(1), seg.JobLevel["1"], seg.JobLevel["3"]];
s.addChart(pres.charts.BAR, [{ name: "Attrition %", labels, values: vals }], Object.assign({}, chartBase, { x: 0.4, y: 1.2, w: 5.6, h: 3.9, barDir: "col", barGapWidthPct: 45,
  chartColors: [HEX.red, HEX.green, HEX.red, HEX.green, HEX.red, HEX.green, HEX.red, HEX.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"",
  valAxisMaxVal: 25, valAxisLabelFormatCode: "0\"%\"", showTitle: true, title: "Attrition rate by segment (%)", titleFontSize: 13, titleColor: "1D2433", catAxisLabelFontSize: 10 }));
const ins = [["Overtime", `${S.overtime_lift.toFixed(1)}x the average attrition rate (19% vs 9% without), and the strongest model driver.`], ["Travel and commute", "Frequent travellers leave at 20%, more than twice the rate of non-travellers."], ["Seniority and tenure", "Level-1 roles lose 17%; attrition falls steadily with level and tenure."]];
ins.forEach((it, i) => { const y = 1.3 + i * 1.25; card(s, 6.2, y, 3.3, 1.1);
  txt(s, it[0], { x: 6.4, y: y + 0.1, w: 2.95, h: 0.3, fontSize: 15, bold: true, color: C.text2 });
  txt(s, it[1], { x: 6.4, y: y + 0.42, w: 2.95, h: 0.65, fontSize: 12.5 }); });
s.addNotes("These are associations in the data, not proven causes. Reducing overtime might not reduce attrition; the pilot on the recommendations slide is how we find out.");

// ---------------------------------------------------------------- 5 model
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "A simple model matches the best; neural nets lag");
const cmp = Object.fromEntries(S.comparison.map(r => [r.model, r.roc_auc]));
const ml = [["Gradient Boosting", cmp["Gradient Boosting"]], ["Logistic Regression", cmp["Logistic Regression"]], ["LDA (discriminant)", cmp["LDA"]], ["Naive Bayes", cmp["Naive Bayes (Gaussian)"]], ["Neural net (tuned)", S.best_nn.auc]];
s.addChart(pres.charts.BAR, [{ name: "ROC-AUC", labels: ml.map(m => m[0]), values: ml.map(m => +m[1].toFixed(3)) }], Object.assign({}, chartBase, { x: 0.4, y: 1.2, w: 5.8, h: 3.9, barDir: "bar", barGapWidthPct: 40,
  chartColors: [HEX.blue, HEX.teal, HEX.red, HEX.green, HEX.purple], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.5, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1,
  showTitle: true, title: "Cross-validated ROC-AUC (0.5 = coin flip)", titleFontSize: 13, titleColor: "1D2433", catAxisOrientation: "maxMin", valAxisLabelFormatCode: "0.0" }));
card(s, 6.4, 1.3, 3.1, 3.7);
txt(s, [{ text: "Deployed: Logistic Regression", options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } },
  { text: `Gradient boosting is only 0.001 AUC higher, far inside the noise (±${S.one_se.toFixed(3)}).`, options: { bullet: true, breakLine: true } },
  { text: "Explainable to HR and legal; probabilities are usable.", options: { bullet: true, breakLine: true } },
  { text: "Neural nets overfit: about 1,470 rows and 172 leavers are too few.", options: { bullet: true } }], { x: 6.6, y: 1.45, w: 2.75, h: 3.4, paraSpaceAfter: 8, fontSize: 13.5 });
s.addNotes("Selection rule: among models within one standard error of the best, choose the simplest. Bayesian and discriminant methods were explored as required; LDA is a useful linear cross-check, Naive Bayes suffers from correlated features.");

// ---------------------------------------------------------------- 6 risk bands
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Risk bands work, but they rank risk, not fate");
s.addChart(pres.charts.BAR, [{ name: "Observed attrition %", labels: ["Low risk", "Medium risk", "High risk"], values: ["Low", "Medium", "High"].map(k => +(rb[k].observed_attrition * 100).toFixed(1)) }],
  Object.assign({}, chartBase, { x: 0.4, y: 1.2, w: 4.9, h: 3.9, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.green, HEX.amber, HEX.red], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0\"%\"", valAxisMaxVal: 35, valAxisLabelFormatCode: "0\"%\"", showTitle: true, title: "Actual attrition within each band", titleFontSize: 13, titleColor: "1D2433" }));
[[pct(rb.High.share_of_employees), `of staff are High risk (${rb.High.employees} people)`, C.accent3], [pct(rb.High.share_of_all_leavers), "of all leavers sit in that band", C.accent3], [pct(M.chosen.recall), `of leavers flagged, at ${pct(M.chosen.precision)} precision`, C.accent2]].forEach((st, i) => {
  const y = 1.3 + i * 1.25; card(s, 5.6, y, 3.9, 1.1);
  txt(s, st[0], { x: 5.8, y: y + 0.12, w: 1.4, h: 0.85, fontFace: "Cambria", fontSize: 34, bold: true, color: st[2], valign: "middle" });
  txt(s, st[1], { x: 7.2, y: y + 0.12, w: 2.2, h: 0.85, fontSize: 13, valign: "middle" }); });
s.addNotes("High-band employees leave at about 2.5 times the company average. The model is moderate (AUC 0.73): it should guide conversations and prioritisation, never be the sole basis of a decision about an individual.");

// ---------------------------------------------------------------- 7 recommendations
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Recommendations: pilot, then scale what works");
const recs = [["Run a controlled retention pilot", `Offer stay-conversations to the ${rb.High.employees} High-risk employees; keep a comparison group to measure real effect.`, C.accent1],
  ["Review overtime and travel load", "Overtime and frequent travel are the largest levers. Audit teams with chronic overtime first.", C.accent5],
  ["Strengthen early-career paths", "Level-1 roles and short-tenure staff leave most. Improve onboarding, promotion pacing and pay progression.", C.accent6],
  ["Put governance first", "Fairness audit on age, gender and marital status; restrict access to HR; scores never decide alone.", C.accent3]];
recs.forEach((r, i) => { const col = i % 2, row = Math.floor(i / 2), x = 0.5 + col * 4.6, y = 1.3 + row * 1.85; card(s, x, y, 4.4, 1.65);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.5, h: 0.5, fill: { color: r[2] }, line: { color: r[2], width: 0 } });
  txt(s, String(i + 1), { x: x + 0.2, y: y + 0.2, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  txt(s, r[0], { x: x + 0.85, y: y + 0.2, w: 3.4, h: 0.5, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
  txt(s, r[1], { x: x + 0.25, y: y + 0.82, w: 3.95, h: 0.8, fontSize: 12.5 }); });
s.addNotes("Recommendations are deliberately framed as a pilot: the data shows association, and the business case depends on how effective interventions turn out to be.");

// ---------------------------------------------------------------- 8 impact
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Impact hinges on how well retention actions work");
const sk = Object.keys(bz.sensitivity);
s.addChart(pres.charts.BAR, [{ name: "Net benefit (thousands)", labels: sk.map(k => k + " retained"), values: sk.map(k => +(bz.sensitivity[k] / 1000).toFixed(0)) }],
  Object.assign({}, chartBase, { x: 0.4, y: 1.2, w: 5.6, h: 3.9, barDir: "col", barGapWidthPct: 45, chartColors: sk.map(k => bz.sensitivity[k] >= 0 ? HEX.teal : HEX.red), showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "#,##0\"k\"", valAxisLabelFormatCode: "#,##0\"k\"", showTitle: true, title: "Net benefit of targeting the High band, by retention success rate", titleFontSize: 12, titleColor: "1D2433" }));
card(s, 6.2, 1.3, 3.3, 3.7);
txt(s, [{ text: `Break-even at about ${pct(bz.breakeven_success_rate)}`, options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } },
  { text: `At 20% success: net ${money(bz.net_benefit_high_band / 1000)}k, or ${pct(bz.net_benefit_high_band / bz.total_attrition_cost, 1)} of attrition cost.`, options: { bullet: true, breakLine: true } },
  { text: `Below ~${pct(bz.breakeven_success_rate)} success the programme loses money.`, options: { bullet: true, breakLine: true } },
  { text: `Assumes ${money(bz.assumptions.intervention_cost)} per action and replacement at 50% of salary.`, options: { bullet: true } }], { x: 6.4, y: 1.45, w: 2.95, h: 3.4, fontSize: 13, paraSpaceAfter: 8 });
s.addNotes("This is the most important caveat in the deck: we do not yet know the true success rate of retention actions. The pilot exists to measure it before committing a full programme budget.");

// ---------------------------------------------------------------- 9 platform
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Built to run, refresh and be audited");
const flow = ["HR data", "Preprocessing pipeline", "Logistic model", "REST scoring API", "HR dashboard"];
flow.forEach((f, i) => { const x = 0.5 + i * 1.82; card(s, x, 1.35, 1.6, 0.95, i === 3 ? C.accent2 : C.background2);
  txt(s, f, { x: x + 0.05, y: 1.35, w: 1.5, h: 0.95, fontSize: 13, bold: true, color: i === 3 ? C.background1 : C.text2, align: "center", valign: "middle" });
  if (i < 4) txt(s, "›", { x: x + 1.6, y: 1.35, w: 0.22, h: 0.95, fontSize: 22, color: C.text2, align: "center", valign: "middle" }); });
const rows = [[ "Ready and tested", "Local REST API (9 tests, live run), model trained under Watson-compatible library versions, retraining logic with data validation, promotion gate and drift check (6 tests)", C.accent4],
  ["Written, awaiting a live account", "Watson Machine Learning deployment, Watson Studio retraining and drift jobs, scheduling. Mock-tested only; the setup guide gives a verification checklist", C.accent2]];
rows.forEach((r, i) => { const y = 2.65 + i * 1.2; card(s, 0.5, y, 9, 1.05);
  s.addShape(pres.shapes.OVAL, { x: 0.7, y: y + 0.32, w: 0.4, h: 0.4, fill: { color: r[2] }, line: { color: r[2], width: 0 } });
  txt(s, r[0], { x: 1.3, y: y + 0.1, w: 3, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  txt(s, r[1], { x: 1.3, y: y + 0.45, w: 8, h: 0.55, fontSize: 12.5 }); });
s.addNotes("Be explicit about status: the IBM Cloud steps could not be executed without an account, so they are documented and mock-tested but not yet proven live.");

// ---------------------------------------------------------------- 10 dashboard
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "An interactive dashboard puts risk in HR's hands");
s.addImage({ path: `${ROOT}/reports/figures/dashboard_overview.png`, x: 0.5, y: 1.25, w: 4.9, h: 4.9 * 1120 / 1400, altText: "Screenshot of the HR attrition analytics dashboard showing KPIs, attrition by department and risk bands" });
txt(s, [{ text: "What HR can do", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } },
  { text: "Filter by department, risk, level, overtime", options: { bullet: true, breakLine: true } },
  { text: "Track retention and attrition KPIs", options: { bullet: true, breakLine: true } },
  { text: "Open a high-risk watch-list", options: { bullet: true, breakLine: true } },
  { text: "Score a what-if employee", options: { bullet: true, breakLine: true } },
  { text: "Check model performance", options: { bullet: true } }], { x: 6.0, y: 1.3, w: 3.5, h: 2.8, paraSpaceAfter: 7, fontSize: 14 });
txt(s, "Works offline as a single HTML file; a Streamlit version scores with the live model.", { x: 6.0, y: 4.15, w: 3.5, h: 0.8, fontSize: 12, color: HEX.muted });
s.addNotes("The what-if panel runs a JavaScript port of the model that matches the Python pipeline to 1e-6 on 300 test records. Department trends use tenure cohorts because the data has no dates.");

// ---------------------------------------------------------------- 11 future
s = pres.addSlide({ masterName: "CONTENT" });
T(s, "Next: a 90-day pilot and a stronger model");
const fut = [["Fairness audit", "Group error rates; reconsider age, gender, marital status", C.accent3], ["Time-to-event models", "Hire and exit dates enable true trends and survival analysis", C.accent5],
  ["Explanations", "SHAP-style 'what would change this score'", C.accent6], ["Uplift modelling", "Target people who respond to action, not just those at risk", C.accent1],
  ["Live Watson rollout", "Deploy, monitor drift and fairness, CI/CD promotion", C.accent2], ["Richer signals", "Engagement surveys and exit-interview text", C.accent4]];
fut.forEach((f, i) => { const col = i % 3, row = Math.floor(i / 3), x = 0.5 + col * 3.05, y = 1.3 + row * 1.7; card(s, x, y, 2.85, 1.5);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.3, h: 0.3, fill: { color: f[2] }, line: { color: f[2], width: 0 } });
  txt(s, f[0], { x: x + 0.65, y: y + 0.17, w: 2.1, h: 0.38, fontSize: 14.5, bold: true, color: C.text2, valign: "middle" });
  txt(s, f[1], { x: x + 0.2, y: y + 0.7, w: 2.5, h: 0.75, fontSize: 12.5 }); });
card(s, 0.5, 4.75, 9, 0.4, C.accent1);
txt(s, "Decision requested: approve a controlled retention pilot and a fairness review before any wider rollout.", { x: 0.7, y: 4.75, w: 8.6, h: 0.4, fontSize: 13.5, bold: true, color: C.background1, valign: "middle" });
s.addNotes("Close on the decision: a pilot with a control group, plus a fairness and legal review.");

pres.writeFile({ fileName: `${ROOT}/reports/Executive_Presentation.pptx` }).then(async f => { await applyTheme(f, THEME); console.log("written", f); });
