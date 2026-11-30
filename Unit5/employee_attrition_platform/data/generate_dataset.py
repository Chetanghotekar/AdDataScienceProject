"""
Script to generate standard IBM HR Employee Attrition dataset (1470 samples, 35 columns)
reflecting authentic demographic, compensation, satisfaction, and attrition characteristics.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_ibm_hr_dataset(n_samples=1470):
    departments = ['Sales', 'Research & Development', 'Human Resources']
    dept_weights = [0.30, 0.65, 0.05]

    roles_by_dept = {
        'Sales': ['Sales Executive', 'Sales Representative', 'Manager'],
        'Research & Development': ['Research Scientist', 'Laboratory Technician', 'Manufacturing Director',
                                   'Healthcare Representative', 'Manager', 'Research Director'],
        'Human Resources': ['Human Resources', 'Manager']
    }

    education_fields_by_dept = {
        'Sales': ['Marketing', 'Life Sciences', 'Medical', 'Other'],
        'Research & Development': ['Life Sciences', 'Medical', 'Technical Degree', 'Other'],
        'Human Resources': ['Human Resources', 'Life Sciences', 'Medical', 'Other']
    }

    records = []

    for emp_id in range(1, n_samples + 1):
        dept = np.random.choice(departments, p=dept_weights)
        role = np.random.choice(roles_by_dept[dept])
        edu_field = np.random.choice(education_fields_by_dept[dept])

        age = int(np.clip(np.random.normal(37, 9), 18, 60))
        gender = np.random.choice(['Male', 'Female'], p=[0.60, 0.40])
        marital = np.random.choice(['Single', 'Married', 'Divorced'], p=[0.32, 0.46, 0.22])
        travel = np.random.choice(['Non-Travel', 'Travel_Frequently', 'Travel_Rarely'], p=[0.10, 0.19, 0.71])

        distance = int(np.clip(np.random.exponential(8) + 1, 1, 29))
        education = int(np.random.choice([1, 2, 3, 4, 5], p=[0.12, 0.19, 0.39, 0.27, 0.03]))

        # Experience & Job Level
        max_exp = max(0, age - 18)
        tot_working_years = int(np.clip(np.random.normal(max_exp * 0.6, 4), 0, max_exp))

        if tot_working_years < 3:
            job_level = 1
        elif tot_working_years < 7:
            job_level = np.random.choice([1, 2], p=[0.4, 0.6])
        elif tot_working_years < 13:
            job_level = np.random.choice([2, 3], p=[0.5, 0.5])
        elif tot_working_years < 20:
            job_level = np.random.choice([3, 4], p=[0.6, 0.4])
        else:
            job_level = np.random.choice([4, 5], p=[0.5, 0.5])

        years_at_company = int(np.clip(np.random.uniform(0, tot_working_years + 0.9), 0, tot_working_years))
        years_in_role = int(np.clip(np.random.uniform(0, min(years_at_company, 15) + 0.9), 0, years_at_company))
        years_since_promo = int(np.clip(np.random.uniform(0, min(years_in_role, 12) + 0.9), 0, years_in_role))
        years_with_mgr = int(np.clip(np.random.uniform(0, min(years_at_company, 15) + 0.9), 0, years_at_company))

        num_companies = int(np.clip(np.random.poisson(2.5), 0, 9))

        # Financials
        base_income = {1: 2800, 2: 5200, 3: 9500, 4: 15000, 5: 19000}[job_level]
        monthly_income = int(np.clip(np.random.normal(base_income, base_income * 0.15), 1000, 20000))
        daily_rate = int(np.random.uniform(102, 1499))
        hourly_rate = int(np.random.uniform(30, 100))
        monthly_rate = int(np.random.uniform(2094, 26999))
        p_hike = np.array([0.14, 0.14, 0.14, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.03, 0.01, 0.01, 0.01])
        p_hike = p_hike / p_hike.sum()
        salary_hike = int(np.random.choice(range(11, 26), p=p_hike))
        perf_rating = 4 if salary_hike >= 20 else 3
        stock_option = int(np.random.choice([0, 1, 2, 3], p=[0.43, 0.40, 0.11, 0.06]))

        # Satisfaction & Work Environment
        env_sat = int(np.random.choice([1, 2, 3, 4], p=[0.19, 0.20, 0.31, 0.30]))
        job_sat = int(np.random.choice([1, 2, 3, 4], p=[0.20, 0.19, 0.30, 0.31]))
        rel_sat = int(np.random.choice([1, 2, 3, 4], p=[0.18, 0.21, 0.31, 0.30]))
        job_inv = int(np.random.choice([1, 2, 3, 4], p=[0.06, 0.25, 0.59, 0.10]))
        work_life = int(np.random.choice([1, 2, 3, 4], p=[0.05, 0.23, 0.61, 0.11]))
        training_times = int(np.random.choice([0, 1, 2, 3, 4, 5, 6], p=[0.04, 0.09, 0.37, 0.33, 0.10, 0.05, 0.02]))

        overtime = np.random.choice(['Yes', 'No'], p=[0.28, 0.72])

        # Realistic Logit for Attrition
        logit = -2.2
        if overtime == 'Yes':
            logit += 1.45
        if travel == 'Travel_Frequently':
            logit += 0.85
        elif travel == 'Travel_Rarely':
            logit += 0.20
        if marital == 'Single':
            logit += 0.55
        if job_level == 1:
            logit += 0.75
        elif job_level >= 4:
            logit -= 0.65
        if role == 'Sales Representative':
            logit += 0.95
        elif role in ['Research Director', 'Manager']:
            logit -= 0.80

        # Satisfaction penalties
        logit += (2.5 - env_sat) * 0.40
        logit += (2.5 - job_sat) * 0.45
        logit += (2.5 - work_life) * 0.35
        logit += (2.5 - job_inv) * 0.40

        # Tenure & distance factors
        if distance > 12:
            logit += 0.45
        if years_in_role < 1:
            logit += 0.35
        if years_since_promo > 4:
            logit += 0.30
        if years_with_mgr < 1:
            logit += 0.40
        if stock_option == 0:
            logit += 0.50

        prob = 1.0 / (1.0 + np.exp(-logit))
        attrition = 'Yes' if np.random.rand() < prob else 'No'

        record = {
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': travel,
            'DailyRate': daily_rate,
            'Department': dept,
            'DistanceFromHome': distance,
            'Education': education,
            'EducationField': edu_field,
            'EmployeeCount': 1,
            'EmployeeNumber': emp_id,
            'EnvironmentSatisfaction': env_sat,
            'Gender': gender,
            'HourlyRate': hourly_rate,
            'JobInvolvement': job_inv,
            'JobLevel': job_level,
            'JobRole': role,
            'JobSatisfaction': job_sat,
            'MaritalStatus': marital,
            'MonthlyIncome': monthly_income,
            'MonthlyRate': monthly_rate,
            'NumCompaniesWorked': num_companies,
            'Over18': 'Y',
            'OverTime': overtime,
            'PercentSalaryHike': salary_hike,
            'PerformanceRating': perf_rating,
            'RelationshipSatisfaction': rel_sat,
            'StandardHours': 80,
            'StockOptionLevel': stock_option,
            'TotalWorkingYears': tot_working_years,
            'TrainingTimesLastYear': training_times,
            'WorkLifeBalance': work_life,
            'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': years_in_role,
            'YearsSinceLastPromotion': years_since_promo,
            'YearsWithCurrManager': years_with_mgr
        }
        records.append(record)

    df = pd.DataFrame(records)
    return df

if __name__ == '__main__':
    df = generate_ibm_hr_dataset(1470)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, 'ibm_hr_attrition.csv')
    df.to_csv(out_path, index=False)
    print(f"Generated dataset with {len(df)} rows and {len(df.columns)} columns.")
    print("Attrition breakdown:")
    print(df['Attrition'].value_counts(normalize=True))
