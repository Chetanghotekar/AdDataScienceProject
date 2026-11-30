"""Generates a synthetic, IBM-HR-style employee attrition dataset with deliberately
injected data-quality problems (missing values, duplicates, outliers, invalid values,
inconsistent labels).

Run from the project root:  python data/generate_raw_data.py
You can replace data/raw/hr_attrition_raw.csv with a real HR file (e.g. the IBM HR
Analytics Attrition dataset) - the notebook works with the same column names.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1470

age = np.clip(rng.normal(37, 9, N).round(), 18, 60).astype(int)
total_years = np.clip(age - 18 - rng.integers(0, 8, N), 0, 40)
job_level = rng.choice([1, 2, 3, 4, 5], N, p=[.36, .36, .15, .08, .05])
income = (2500 + job_level * 2800 + total_years * 120 + rng.normal(0, 900, N)).clip(1050).round().astype(int)
years_company = np.minimum(total_years, np.clip(rng.gamma(2.2, 3.0, N).round(), 0, 40)).astype(int)
yrs_role = np.minimum(years_company, rng.integers(0, 15, N))
yrs_promo = np.minimum(years_company, rng.integers(0, 15, N))
yrs_mgr = np.minimum(years_company, rng.integers(0, 15, N))
overtime = rng.choice(["Yes", "No"], N, p=[.28, .72])
travel = rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], N, p=[.7, .19, .11])
dept = rng.choice(["Sales", "Research & Development", "Human Resources"], N, p=[.31, .65, .04])
roles = {
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Research & Development": ["Research Scientist", "Laboratory Technician", "Manufacturing Director",
                               "Healthcare Representative", "Research Director"],
    "Human Resources": ["Human Resources", "Manager"],
}
role = np.array([rng.choice(roles[d]) for d in dept])
jobsat = rng.integers(1, 5, N)
envsat = rng.integers(1, 5, N)
relsat = rng.integers(1, 5, N)
wlb = rng.integers(1, 5, N)
marital = rng.choice(["Single", "Married", "Divorced"], N, p=[.32, .46, .22])
dist = rng.integers(1, 30, N)

logit = (-2.2 + 1.3 * (overtime == "Yes") + 0.7 * (travel == "Travel_Frequently") + 0.6 * (marital == "Single")
         - 0.00025 * (income - 6000) - 0.35 * (jobsat - 2.5) - 0.3 * (envsat - 2.5) - 0.25 * (wlb - 2.5)
         + 0.02 * (dist - 10) - 0.06 * years_company + 0.05 * yrs_promo)
p = 1 / (1 + np.exp(-logit))
attr = np.where(rng.random(N) < p, "Yes", "No")

df = pd.DataFrame({
    "EmployeeNumber": np.arange(1001, 1001 + N), "Age": age, "Attrition": attr, "BusinessTravel": travel,
    "DailyRate": rng.integers(100, 1500, N), "Department": dept, "DistanceFromHome": dist,
    "Education": rng.integers(1, 6, N),
    "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"],
                                 N, p=[.41, .32, .11, .09, .05, .02]),
    "EmployeeCount": 1, "EnvironmentSatisfaction": envsat, "Gender": rng.choice(["Male", "Female"], N, p=[.6, .4]),
    "HourlyRate": rng.integers(30, 100, N), "JobInvolvement": rng.integers(1, 5, N), "JobLevel": job_level,
    "JobRole": role, "JobSatisfaction": jobsat, "MaritalStatus": marital, "MonthlyIncome": income,
    "MonthlyRate": rng.integers(2000, 27000, N), "NumCompaniesWorked": rng.integers(0, 10, N), "Over18": "Y",
    "OverTime": overtime, "PercentSalaryHike": rng.integers(11, 26, N),
    "PerformanceRating": rng.choice([3, 4], N, p=[.85, .15]),
    "RelationshipSatisfaction": relsat, "StandardHours": 80,
    "StockOptionLevel": rng.choice([0, 1, 2, 3], N, p=[.43, .4, .11, .06]),
    "TotalWorkingYears": total_years, "TrainingTimesLastYear": rng.integers(0, 7, N), "WorkLifeBalance": wlb,
    "YearsAtCompany": years_company, "YearsInCurrentRole": yrs_role,
    "YearsSinceLastPromotion": yrs_promo, "YearsWithCurrManager": yrs_mgr,
})

# ---------------- inject data-quality problems ----------------
for c in ["MonthlyIncome", "Age", "JobSatisfaction", "EnvironmentSatisfaction", "TotalWorkingYears", "BusinessTravel",
          "EducationField", "DistanceFromHome", "WorkLifeBalance", "OverTime"]:
    frac = {"MonthlyIncome": .04, "Age": .02, "JobSatisfaction": .03, "EnvironmentSatisfaction": .02,
            "TotalWorkingYears": .03, "BusinessTravel": .02, "EducationField": .03, "DistanceFromHome": .02,
            "WorkLifeBalance": .02, "OverTime": .01}[c]
    if pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].astype(float)
    else:
        df[c] = df[c].astype(object)
    idx = rng.choice(df.index, int(frac * N), replace=False)
    df.loc[idx, c] = np.nan

df["Age"] = df["Age"].astype(float)
for i in rng.choice(df.index, 12, replace=False):          # extreme salaries
    df.loc[i, "MonthlyIncome"] = rng.integers(40000, 120000)
for i in rng.choice(df.index, 6, replace=False):           # impossible tenure
    df.loc[i, "YearsAtCompany"] = rng.integers(45, 70)
for i in rng.choice(df.index, 4, replace=False):           # invalid ages
    df.loc[i, "Age"] = rng.choice([5, 150, 999])
for i in rng.choice(df.index, 3, replace=False):           # negative distance
    df.loc[i, "DistanceFromHome"] = -rng.integers(1, 10)
for i in rng.choice(df.index, 25, replace=False):          # inconsistent labels
    df.loc[i, "Department"] = rng.choice(["sales", " Sales ", "RESEARCH & DEVELOPMENT", "research & development"])
for i in rng.choice(df.index, 20, replace=False):
    df.loc[i, "Attrition"] = rng.choice(["yes", "no", "Y", "N"])
for i in rng.choice(df.index, 15, replace=False):
    df.loc[i, "Gender"] = rng.choice(["male", "FEMALE", "M", "F"])

# exact duplicate rows (records exported twice)
dups = df.sample(35, random_state=1)
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
df.to_csv("data/raw/hr_attrition_raw.csv", index=False)
print("Raw dataset written:", df.shape)
