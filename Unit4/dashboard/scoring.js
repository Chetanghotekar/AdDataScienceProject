// JavaScript port of the deployed pipeline (impute is not needed: callers supply a full record, gaps use training defaults).
// Order mirrors src/hr_preprocessing.py:  cap -> derived features -> scale / encode -> logistic regression.
function scoreEmployee(spec, e) {
  const x = Object.assign({}, spec.defaults, e);
  const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  spec.capCols.forEach(c => { x[c] = clip(x[c], spec.cap[c][0], spec.cap[c][1]); });
  const travelMap = { "Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2 };
  const sat = (x.EnvironmentSatisfaction + x.JobSatisfaction + x.RelationshipSatisfaction + x.WorkLifeBalance) / 4;
  const ot = x.OverTime === "Yes" ? 1 : 0;
  x.IncomePerJobLevel = x.MonthlyIncome / Math.max(x.JobLevel, 1);
  x.TenureRatio = x.YearsAtCompany / (x.TotalWorkingYears + 1);
  x.AvgYearsPerCompany = x.TotalWorkingYears / (x.NumCompaniesWorked + 1);
  x.PromotionGapRatio = x.YearsSinceLastPromotion / (x.YearsAtCompany + 1);
  x.ManagerStability = x.YearsWithCurrManager / (x.YearsAtCompany + 1);
  x.SatisfactionIndex = sat;
  const tr = travelMap[x.BusinessTravel]; x.CommuteTravelBurden = x.DistanceFromHome * (tr === undefined ? 1 : tr);
  x.OvertimeLowSatisfaction = (ot === 1 && sat < 2.5) ? 1 : 0;
  const age = clip(x.Age, 18, 65); x.AgeGroup = age <= 29 ? 0 : age <= 39 ? 1 : age <= 49 ? 2 : 3;
  const ty = clip(x.YearsAtCompany, 0, 60); x.TenureBand = ty <= 1 ? 0 : ty <= 5 ? 1 : ty <= 10 ? 2 : 3;

  let z = spec.intercept; const contrib = {};
  spec.cols.forEach((c, i) => {
    let v;
    const si = spec.scaleCols.indexOf(c);
    if (si >= 0) v = (x[c] - spec.mean[si]) / spec.scale[si];
    else if (c === "BusinessTravel") v = tr === undefined ? -1 : tr;
    else if (c === "Gender") v = x.Gender === "Male" ? 1 : x.Gender === "Female" ? 0 : -1;
    else if (c === "OverTime") v = ot;
    else {
      const nom = spec.nominal.find(n => c.startsWith(n + "_"));
      v = nom ? (x[nom] === c.slice(nom.length + 1) ? 1 : 0) : x[c];
    }
    contrib[c] = spec.coef[i] * v; z += contrib[c];
  });
  return { p: 1 / (1 + Math.exp(-z)), contrib };
}
if (typeof module !== "undefined") module.exports = { scoreEmployee };
