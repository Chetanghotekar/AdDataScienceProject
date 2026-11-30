const fs = require("fs");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel, AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber } = D;

const ROOT = "/home/claude/proj/Employee_Attrition_Analytics_Platform";
const S = JSON.parse(fs.readFileSync(`${ROOT}/docs/analytics_summary.json`));
const M = JSON.parse(fs.readFileSync(`${ROOT}/models/model_metrics.json`));
const f3 = (v) => Number(v).toFixed(3), pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const money = (v) => Math.round(v).toLocaleString("en-US");

const W = 9026;   // A4 text width in DXA (1" margins)
const NAVY = "1F2A44";
const p = (text, o = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, ...o, children: Array.isArray(text) ? text : [new TextRun(text)] });
const b = (t) => new TextRun({ text: t, bold: true });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 }, children: Array.isArray(t) ? t : [new TextRun(t)] });
const cap = (t) => new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });
const border = { style: BorderStyle.SINGLE, size: 4, color: "C9CFDA" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(header, rows, widths, opts = {}) {
  const mk = (txt, w, head, bold) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: NAVY, type: ShadingType.CLEAR } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: [new TextRun({ text: String(txt), bold: head || bold, color: head ? "FFFFFF" : undefined, size: 19 })] })] });
  return new Table({ width: { size: widths.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => mk(h, widths[i], true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => mk(c, widths[i], false, opts.boldRow === ri)) }))] });
}
function img(file, wpx, hpx) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 60 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(`${ROOT}/reports/figures/${file}`), transformation: { width: wpx, height: hpx },
      altText: { title: file, description: file, name: file } })] });
}
function dims(file) { const b = fs.readFileSync(`${ROOT}/reports/figures/${file}`); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function fig(file, wpx, text) { const [w, h] = dims(file); return [img(file, wpx, Math.round(wpx * h / w)), cap(text)]; }

const c = M.chosen, bz = S.business, rb = Object.fromEntries(S.risk_bands.map(r => [r.risk, r]));
const cands = S.comparison.map(r => [r.model, r.family, f3(r.roc_auc), f3(r.pr_auc), f3(r.f1), f3(r.recall), f3(r.brier)]);
const sens = Object.entries(bz.sensitivity).map(([k, v]) => [k, money(v), v >= 0 ? "pays off" : "loses money"]);

const children = [
  // ---------- title
  new Paragraph({ spacing: { before: 2400, after: 120 }, children: [new TextRun({ text: "Employee Attrition Analytics Platform", bold: true, size: 52, color: NAVY })] }),
  new Paragraph({ spacing: { after: 400 }, children: [new TextRun({ text: "Final Technical Report", size: 32, color: "555555" })] }),
  p("Advanced analytics, deployment architecture, HR dashboard and business case"),
  p([new TextRun({ text: "Dataset: synthetic IBM-style HR attrition data (1,470 employees after cleaning). All numbers in this report come from the notebooks and artefacts in the accompanying repository and can be reproduced with the commands in Appendix A.", italics: true, color: "555555" })]),
  new Paragraph({ children: [new PageBreak()] }),

  // ---------- summary
  h1("1. Executive summary"),
  p(`HR needs an early-warning view of who is likely to leave. We built an end-to-end platform: a leak-free preprocessing pipeline, a comparison of twelve models from four families (classical ML, neural networks, Bayesian and discriminant analysis), a scoring REST API, a deployment/retraining design for IBM Watson Studio and Watson Machine Learning, and an interactive HR dashboard.`),
  bullet([b("Best model: "), new TextRun(`${c.model} (cross-validated ROC-AUC ${f3(c.roc_auc)}, PR-AUC ${f3(c.pr_auc)} against a ${pct(S.attrition_rate)} base rate). It is statistically tied with Gradient Boosting, LDA and a balanced logistic model, so the simplest, most explainable member of that group was chosen.`)]),
  bullet([b("Neural networks lose here. "), new TextRun(`Best tuned MLP reaches AUC ${f3(S.best_nn.auc)} versus ${f3(c.roc_auc)}: about 1,470 rows and 172 leavers are too few for a flexible model.`)]),
  bullet([b("Risk bands are usable. "), new TextRun(`Observed attrition rises from ${pct(rb.Low.observed_attrition)} (Low) to ${pct(rb.Medium.observed_attrition)} (Medium) and ${pct(rb.High.observed_attrition)} (High). The High band is ${pct(rb.High.share_of_employees, 0)} of staff and holds ${pct(rb.High.share_of_all_leavers, 0)} of leavers, about 2.5 times the average rate.`)]),
  bullet([b("The model is moderate, not magic. "), new TextRun(`Recall is ${pct(c.recall, 0)} at ${pct(c.precision, 0)} precision (threshold ${c.best_threshold}). It ranks risk; it does not identify individual leavers reliably.`)]),
  bullet([b("Business case is conditional. "), new TextRun(`Targeting the High band pays off only if retention actions succeed for more than about ${pct(bz.breakeven_success_rate, 0)} of would-be leavers (under stated cost assumptions); at ${pct(bz.assumptions.success_rate, 0)} success the net benefit is ${money(bz.net_benefit_high_band)} currency units.`)]),
  bullet([b("Deployment status. "), new TextRun("The local REST API is tested end to end. The Watson Studio / Watson Machine Learning deployment and job scripts are written and unit-tested against a mock client, but have not been run on a live IBM Cloud account (Section 7).")]),

  // ---------- business problem
  h1("2. Business problem and objectives"),
  p(`Voluntary attrition costs recruiting, onboarding and lost productivity. In this dataset ${S.leavers} of ${S.headcount} employees (${pct(S.attrition_rate)}) left; at an assumed replacement cost of 50% of annual salary the total is about ${money(bz.total_attrition_cost)} currency units. Objectives: (1) rank employees by attrition risk, (2) understand drivers, (3) put scoring into a governed, automatable service, (4) give HR a dashboard, (5) quantify value and risks.`),

  // ---------- data
  h1("3. Data and preparation"),
  p("The raw extract (1,505 rows, 35 columns) was cleaned in Unit 2: 35 duplicate rows removed, inconsistent labels standardised, impossible values (age 5/150/999, negative distance, tenure beyond career length) set to missing, remaining gaps imputed (salary by job-level median, other numeric by median, categorical by mode), constant columns dropped. Statistical outliers are capped inside the pipeline (IQR rule, learned on training data only) rather than deleted."),
  p("Ten derived HR features were added (e.g. SatisfactionIndex, PromotionGapRatio, TenureRatio, CommuteTravelBurden, OvertimeLowSatisfaction). The complete preprocessing is one scikit-learn pipeline (impute, cap, derive, encode and scale) that is re-fitted inside every cross-validation fold so no information leaks from validation data. Full detail: docs/Data_Cleaning_Report.md and docs/Feature_Engineering_Report.md."),

  // ---------- method
  h1("4. Evaluation design"),
  p(`With only ${pct(S.attrition_rate)} positives, accuracy is meaningless (predicting "stays" for everyone scores ${pct(1 - S.attrition_rate)}). Models were compared with stratified 5-fold cross-validation using out-of-fold predictions and these metrics: ROC-AUC (ranking), PR-AUC, F1, recall, precision (at the F1-optimal threshold) and Brier score (probability quality). Fold-to-fold AUC varies by about 0.03 (standard error ${f3(S.one_se)}), so differences below roughly 0.015 are not meaningful.`),

  // ---------- advanced analytics
  h1("5. Advanced analytics"),
  h2("5.1 Neural networks versus classical machine learning"),
  p(`Classical models (regularised logistic regression, random forest, gradient boosting, SVM, k-NN) were compared with multilayer perceptrons of 8 to 64-32 units across L2 strengths from 0.0001 to 10. The best neural network (hidden layers ${S.best_nn.hidden}, alpha ${S.best_nn.alpha}) reaches AUC ${f3(S.best_nn.auc)}. Stronger regularisation helps steadily, but even then networks trail logistic regression by about 0.09 AUC. The signal in this data is largely additive (overtime, income, satisfaction, travel, marital status), which linear models capture without the variance penalty of a network.`),
  ...fig("fig_nn_regularisation.png", 400, "Figure 1. Neural-network capacity vs regularisation (CV ROC-AUC); dashed line is logistic regression."),
  h2("5.2 Bayesian classification"),
  p(`Three Bayesian ideas were explored. (a) Bayes' theorem by hand: P(leave | overtime) = ${pct(S.overtime_attrition)}, which matches the direct count and equals a lift of ${S.overtime_lift.toFixed(1)}x over the company rate (${pct(S.no_overtime_attrition)} without overtime). (b) Gaussian Naive Bayes reaches AUC ${f3(S.comparison.find(r => r.model.startsWith("Naive")).roc_auc)}; its independence assumption is clearly violated because tenure variables are strongly correlated. (c) Beta-Binomial posteriors give credible intervals for department attrition, which matter for small groups (Human Resources has only 56 staff, 6 leavers).`),
  ...fig("fig_dept_posterior.png", 400, "Figure 2. Posterior distributions of department attrition rate (flat prior)."),
  h2("5.3 Discriminant analysis"),
  p(`LDA assumes multivariate-normal features with equal class covariances. Checks on the continuous features: only MonthlyIncome is strongly skewed, but Box's M rejects equal covariances (p = ${S.boxm_p.toFixed(4)}; note that with large n this test is very sensitive), the leaver class has only 172 rows, and unregularised QDA fails outright because the covariance matrix is not full rank. LDA performs on par with logistic regression (AUC ${f3(S.lda_auc)}) and is a useful linear cross-check. Regularised QDA reaches ${f3(S.qda_auc)}. Verdict: appropriate as a secondary model, not as the primary one.`),
  h2("5.4 Model comparison and selection"),
  table(["Model", "Family", "ROC-AUC", "PR-AUC", "F1", "Recall", "Brier"], cands, [2700, 1700, 900, 900, 800, 1000, 1026], { boldRow: cands.findIndex(r => r[0] === c.model) }),
  cap(`Table 1. Out-of-fold results, 5-fold stratified CV, sorted by ROC-AUC. Deployed model in bold.`),
  ...fig("fig_model_comparison.png", 440, "Figure 3. ROC-AUC by model with one standard error."),
  p([b("Selection rule: "), new TextRun(`among models within one standard error (${f3(S.one_se)}) of the best AUC, choose the simplest. Candidates in the band: ${S.eligible.join(", ")}. Gradient Boosting is 0.001 AUC higher than logistic regression, which is noise. Logistic regression is explainable, produces usable probabilities and is easy to deploy.`)]),

  // ---------- performance
  h1("6. Model performance, risk categories and drivers"),
  table(["Metric (deployed model, CV)", "Value"], [["ROC-AUC", f3(c.roc_auc)], ["PR-AUC (base rate " + f3(S.attrition_rate) + ")", f3(c.pr_auc)], ["F1 at threshold " + c.best_threshold, f3(c.f1)], ["Recall", f3(c.recall)], ["Precision", f3(c.precision)], ["Brier score", f3(c.brier)]], [5400, 3626]),
  cap("Table 2. Performance of the deployed model."),
  ...fig("fig_roc_pr.png", 520, "Figure 4. Out-of-fold ROC and precision-recall curves for the leading models."),
  p("Risk categories use fixed probability bands (Low < 0.10, Medium 0.10-0.25, High >= 0.25) on out-of-fold scores:"),
  table(["Band", "Employees", "Share of staff", "Observed attrition", "Share of all leavers"], ["Low", "Medium", "High"].map(k => [k, rb[k].employees, pct(rb[k].share_of_employees, 0), pct(rb[k].observed_attrition), pct(rb[k].share_of_all_leavers, 0)]), [1500, 1500, 1800, 2126, 2100]),
  cap("Table 3. Risk-band validation. Attrition rises monotonically from Low to High."),
  p([b("Drivers. "), new TextRun(`Raising risk (odds ratio per standard deviation or versus category absent): OverTime ${S.drivers_up.OverTime}, single marital status ${S.drivers_up.MaritalStatus_Single}, promotion-gap ratio ${S.drivers_up.PromotionGapRatio}, frequent business travel ${S.drivers_up.BusinessTravel}, commute-travel burden ${S.drivers_up.CommuteTravelBurden}. Lowering risk: longer tenure band ${S.drivers_down.TenureBand}, higher satisfaction index ${S.drivers_down.SatisfactionIndex}, higher job level ${S.drivers_down.JobLevel}, higher income ${S.drivers_down.MonthlyIncome}. Age (${S.drivers_up.Age}) and AgeGroup (${S.drivers_down.AgeGroup}) point in opposite directions because they are collinear with tenure and career length, so they should not be read individually.`)]),
  p("Segment view (attrition %): Sales 14.2 vs 10.7 in R&D and HR; overtime 19.2 vs 8.9 without; frequent travellers 20.2 vs 8.7 non-travellers; single employees 16.7 vs about 9 for married/divorced; job level 1 at 17.4 falling to 4.5 at level 4. These are associations in synthetic data, not proven causes."),
  ...fig("fig_drivers.png", 400, "Figure 5. Strongest logistic-regression drivers."),

  // ---------- business value
  h1("7. Business impact"),
  p(`Assumptions (editable in notebook 02, section 7): replacement cost ${pct(bz.assumptions.replacement_cost_pct, 0)} of annual salary, ${money(bz.assumptions.intervention_cost)} per retention action, ${pct(bz.assumptions.success_rate, 0)} of would-be leavers retained. Intervening on the High band (${bz.high_flagged} employees, ${bz.high_leavers_captured} of whom actually left in the data) yields a net benefit of ${money(bz.net_benefit_high_band)}, i.e. ${pct(bz.net_benefit_high_band / bz.total_attrition_cost)} of total attrition cost.`),
  table(["Retention success rate", "Net benefit", "Result"], sens, [3000, 3000, 3026]),
  cap(`Table 4. Sensitivity. Break-even is about ${pct(bz.breakeven_success_rate, 1)}.`),
  p("The honest reading: the programme is attractive only if interventions are cheap and reasonably effective, and the success rate is unknown until piloted. Recommendation: run a controlled pilot with a held-out comparison group before scaling."),
  ...fig("fig_net_benefit.png", 380, "Figure 6. Net benefit by intervention threshold."),

  // ---------- deployment
  h1("8. Deployment architecture"),
  h2("8.1 Scoring service"),
  p("A FastAPI service (api/app.py) exposes POST /v1/predict (probability, class, risk band, top risk and protective factors), GET /v1/model (model card), GET /v1/risk-scores and a Watson-compatible route that accepts the input_data fields/values payload. Inputs are validated (ranges, allowed labels, unknown fields rejected). Nine automated tests pass, and a live server was exercised with curl to produce the examples in docs/API_Documentation.md."),
  h2("8.2 IBM Watson Studio and Watson Machine Learning"),
  p("The pipeline contains custom transformer classes, which a stock Watson runtime cannot unpickle. The design therefore packages them as a pip_zip package extension, attaches it to a custom software specification built on an IBM base runtime, stores the model (scikit-learn model type) in a deployment space and creates an online deployment. Model artefacts must be trained with library versions matching the Watson runtime; training and scoring were verified under scikit-learn 1.3.2 and pandas 2.1.4 (identical model choice and AUC), and watson/requirements-watson.txt pins them."),
  p("Automated retraining is a Watson Studio job (retrain_job.py): validate data, train all candidates, apply the one-standard-error rule, compare with the live champion, store a new model version, update the deployment in place and smoke-test it. A second weekly job (drift_check.py) computes the Population Stability Index on key features and can trigger retraining through the Watson Data API."),
  table(["Component", "Status"], [
    ["Local REST API, 9 tests, live curl run", "Verified"],
    ["Model trains and scores under Watson-era library versions", "Verified"],
    ["Retraining job logic (dry run), data validation, promotion gate, drift PSI", "Verified offline, 6 tests"],
    ["Deploy / update calls against IBM watsonx.ai Runtime", "Written, mock-tested only; not run on a live account"],
    ["Job creation, scheduling and Jobs REST trigger", "Written from IBM documentation; not run on a live account"],
  ], [5600, 3426]),
  cap("Table 5. Verification status. See watson/README.md for the step-by-step checklist to complete on a real account."),

  // ---------- dashboard
  h1("9. HR analytics dashboard"),
  p("Two versions share one design. dashboard/hr_dashboard.html is a standalone, offline file (Plotly embedded) with filters for department, risk category, job level and overtime; it shows HR KPIs (retention rate, attrition rate, headcount, leavers, high-risk count, average predicted risk, model AUC), attrition by department, a tenure-cohort trend per department, risk-band distribution and validation, a high-risk watch-list, workforce demographics, model comparison with performance metrics, driver odds ratios and a what-if predictor. The predictor runs a JavaScript port of the deployed model; it matches the Python pipeline to within 1e-6 on 300 real records (automated test). dashboard/app.py is a Streamlit version that scores with the live model."),
  p("Limitation: the data has no calendar dates, so department 'trends' are shown by tenure cohort rather than over time. With real data, add hire and exit dates to get monthly or quarterly trends."),

  // ---------- governance
  h1("10. Risks, ethics and limitations"),
  bullet([b("Synthetic data. "), new TextRun("Relationships were generated by a known process; real HR data will be noisier and the ranking of models may differ. The workflow is the transferable part.")]),
  bullet([b("Small positive class. "), new TextRun("172 leavers limit what any model can learn; results carry roughly +/-0.03 AUC uncertainty.")]),
  bullet([b("Protected attributes. "), new TextRun("The model uses age, gender and marital status. No fairness audit (group error rates, disparate impact) has been done. Before real use, assess these, consider removing them, and obtain legal and works-council review.")]),
  bullet([b("Association is not causation. "), new TextRun("Reducing overtime may or may not lower attrition; only an intervention pilot can show this.")]),
  bullet([b("Privacy and misuse. "), new TextRun("Scores are sensitive personal data. Restrict access to HR, log use, never share with line managers without policy approval, and never use a score as the sole basis for an employment decision.")]),
  bullet([b("Imputation fallback. "), new TextRun("The API imputes omitted fields; explanations for records with many gaps can be misleading. Send complete records.")]),
  bullet([b("Calibration drift. "), new TextRun("Risk bands were set on this dataset. Re-validate band calibration after every retrain.")]),

  // ---------- future
  h1("11. Future enhancements"),
  bullet("Fairness and bias audit with mitigation; counterfactual 'what would change this score' explanations (SHAP)."),
  bullet("Time-aware modelling (survival analysis / time-to-event) once hire and exit dates are available; true monthly trend dashboards."),
  bullet("Bayesian logistic regression for per-employee uncertainty; probability calibration monitoring."),
  bullet("Pilot-driven uplift modelling to target interventions at employees who will respond, not just those at risk."),
  bullet("Live Watson deployment with monitoring (drift, fairness) and a CI/CD promotion workflow; integration with the HRIS."),
  bullet("Text signals from exit interviews and engagement surveys."),

  // ---------- appendix
  h1("Appendix A. Reproducing the results"),
  p("From the repository root:"),
  ...["pip install -r requirements.txt", "python src/train.py                      # model comparison and export", "jupyter nbconvert --execute notebooks/02_Advanced_Analytics.ipynb", "uvicorn api.app:app --port 8000          # REST API; docs at /docs", "python dashboard/build_dashboard.py      # offline dashboard", "streamlit run dashboard/app.py", "pytest -q                                # 17 tests"].map(t => new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: t, font: "Courier New", size: 18 })] })),
  h1("Appendix B. Repository layout"),
  table(["Path", "Contents"], [
    ["data/", "raw and clean HR data, risk scores, generator script"],
    ["src/", "hr_preprocessing.py (pipeline), train.py (comparison, selection, export)"],
    ["notebooks/", "01 data preparation, 02 advanced analytics (executed)"],
    ["api/, docs/", "FastAPI service; API documentation, OpenAPI spec, earlier Unit 2 reports"],
    ["watson/", "deployment, retraining job, drift check, scoring client, setup guide"],
    ["dashboard/", "standalone HTML dashboard, Streamlit app, JS model port"],
    ["reports/", "this report, executive presentation, figures"],
    ["tests/, .github/", "17 automated tests; CI workflow"],
  ], [2200, 6826]),
];

const doc = new Document({
  creator: "HR Analytics Student", title: "Employee Attrition Analytics Platform - Final Technical Report",
  styles: {
    default: { document: { run: { font: "Arial", size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 30, bold: true, color: NAVY }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 24, bold: true, color: "2F5FB3" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Employee Attrition Analytics Platform  |  page ", size: 16, color: "777777" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "777777" })] })] }) },
    children }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(`${ROOT}/reports/Final_Technical_Report.docx`, buf); console.log("written"); });
