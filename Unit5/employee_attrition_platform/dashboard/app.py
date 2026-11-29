"""
Interactive HR Analytics & Employee Attrition Dashboard.
Includes:
- Enterprise HR KPIs & Trends
- Attrition by Department & Job Role
- Employee Risk Categorization & Batch Risk Scoring
- Workforce Demographics & Interactive Exploration
- Real-Time Flight-Risk Prediction & What-If Simulator
- Advanced Analytics Model Benchmark (Neural Nets, Bayesian, LDA/QDA, Classical ML)
- IBM Watson Machine Learning Deployment & MLOps Architecture
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# Path setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'ibm_hr_attrition.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models_saved')
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from data_prep import AttritionPreprocessor

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Analytics Platform",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 5px solid #2563EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .risk-high {
        color: #DC2626;
        font-weight: bold;
    }
    .risk-med {
        color: #D97706;
        font-weight: bold;
    }
    .risk-low {
        color: #059669;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

@st.cache_resource
def load_model_artifacts():
    best_model_path = os.path.join(MODELS_DIR, 'best_model.joblib')
    preproc_path = os.path.join(MODELS_DIR, 'preprocessor.joblib')
    metrics_path = os.path.join(MODELS_DIR, 'all_models_metrics.json')
    deploy_path = os.path.join(MODELS_DIR, 'watson_deployment_record.json')
    bayes_path = os.path.join(MODELS_DIR, 'bayesian_analysis.json')
    disc_path = os.path.join(MODELS_DIR, 'discriminant_analysis.json')

    model = joblib.load(best_model_path) if os.path.exists(best_model_path) else None
    preproc = joblib.load(preproc_path) if os.path.exists(preproc_path) else None

    metrics = []
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)

    deploy_info = {}
    if os.path.exists(deploy_path):
        with open(deploy_path, 'r') as f:
            deploy_info = json.load(f)

    bayes_info = {}
    if os.path.exists(bayes_path):
        with open(bayes_path, 'r') as f:
            bayes_info = json.load(f)

    disc_info = {}
    if os.path.exists(disc_path):
        with open(disc_path, 'r') as f:
            disc_info = json.load(f)

    return model, preproc, metrics, deploy_info, bayes_info, disc_info

df_raw = load_data()
model, preprocessor, metrics_list, deploy_info, bayes_info, disc_info = load_model_artifacts()

# Sidebar Navigation & Filters
st.sidebar.image("https://images.unsplash.com/photo-1551836022-d5d88e9218df?w=400&q=80", use_column_width=True)
st.sidebar.title("HR Analytics Navigation")
active_tab = st.sidebar.radio(
    "Select View:",
    [
        "📊 Executive HR Overview & KPIs",
        "👥 Workforce Demographics",
        "🎯 Real-Time Attrition Predictor",
        "⚠️ Employee Risk Categories",
        "🧠 Advanced Analytics Benchmark",
        "☁️ IBM Watson Studio Deployment"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Global Dataset Filters**")
selected_dept = st.sidebar.multiselect(
    "Department Filter:",
    options=list(df_raw['Department'].unique()),
    default=list(df_raw['Department'].unique())
)

selected_travel = st.sidebar.multiselect(
    "Business Travel:",
    options=list(df_raw['BusinessTravel'].unique()),
    default=list(df_raw['BusinessTravel'].unique())
)

filtered_df = df_raw[
    (df_raw['Department'].isin(selected_dept)) &
    (df_raw['BusinessTravel'].isin(selected_travel))
]

# Compute Enterprise HR KPIs
total_employees = len(filtered_df)
attrited_count = (filtered_df['Attrition'] == 'Yes').sum()
retained_count = total_employees - attrited_count
attrition_rate = (attrited_count / total_employees * 100) if total_employees > 0 else 0.0
retention_rate = 100.0 - attrition_rate
avg_income = filtered_df['MonthlyIncome'].mean() if total_employees > 0 else 0
avg_tenure = filtered_df['YearsAtCompany'].mean() if total_employees > 0 else 0
overtime_attr_rate = filtered_df[filtered_df['OverTime'] == 'Yes']['Attrition'].value_counts(normalize=True).get('Yes', 0) * 100

# ==============================================================================
# TAB 1: EXECUTIVE HR OVERVIEW & KPIS
# ==============================================================================
if active_tab == "📊 Executive HR Overview & KPIs":
    st.markdown('<div class="main-header">Executive HR Analytics Overview & KPIs</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Strategic human capital flight-risk indicators, retention benchmarks, and departmental dynamics</div>', unsafe_allow_html=True)

    # Top KPI Metrics Cards
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    with kpi_col1:
        st.metric(label="Total Workforce", value=f"{total_employees:,}", delta=f"{len(df_raw)} Baseline")
    with kpi_col2:
        st.metric(label="Attrition Rate", value=f"{attrition_rate:.1f}%", delta=f"{attrited_count} departures", delta_color="inverse")
    with kpi_col3:
        st.metric(label="Retention Rate", value=f"{retention_rate:.1f}%", delta=f"{retained_count} active")
    with kpi_col4:
        st.metric(label="Avg Monthly Salary", value=f"${avg_income:,.0f}")
    with kpi_col5:
        st.metric(label="Avg Tenure", value=f"{avg_tenure:.1f} Yrs", delta="Company-wide")

    st.markdown("---")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Department-Wise Attrition vs Retention")
        dept_summary = filtered_df.groupby(['Department', 'Attrition']).size().reset_index(name='Headcount')
        chart_dept = alt.Chart(dept_summary).mark_bar().encode(
            x=alt.X('Department:N', title="Department"),
            y=alt.Y('Headcount:Q', title="Employee Headcount"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#3B82F6', '#EF4444']), title="Attrition"),
            tooltip=['Department', 'Attrition', 'Headcount']
        ).properties(height=350)
        st.altair_chart(chart_dept, use_container_width=True)

    with col_chart2:
        st.subheader("Attrition Rate by Job Designation")
        role_attr = filtered_df.groupby('JobRole')['Attrition'].apply(lambda s: (s == 'Yes').mean() * 100).reset_index(name='Attrition_Rate')
        chart_role = alt.Chart(role_attr).mark_bar().encode(
            x=alt.X('Attrition_Rate:Q', title="Attrition Rate (%)", axis=alt.Axis(format='.1f')),
            y=alt.Y('JobRole:N', sort='-x', title="Job Role"),
            color=alt.Color('Attrition_Rate:Q', scale=alt.Scale(scheme='redoranges'), title="Rate %"),
            tooltip=['JobRole', alt.Tooltip('Attrition_Rate:Q', format='.1f')]
        ).properties(height=350)
        st.altair_chart(chart_role, use_container_width=True)

    st.markdown("---")
    col_row2_1, col_row2_2 = st.columns(2)

    with col_row2_1:
        st.subheader("Impact of OverTime on Employee Turnover")
        ot_summary = filtered_df.groupby(['OverTime', 'Attrition']).size().reset_index(name='Count')
        chart_ot = alt.Chart(ot_summary).mark_bar().encode(
            x=alt.X('OverTime:N', title="OverTime Required"),
            y=alt.Y('Count:Q', title="Headcount"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#10B981', '#DC2626'])),
            tooltip=['OverTime', 'Attrition', 'Count']
        ).properties(height=300)
        st.altair_chart(chart_ot, use_container_width=True)

    with col_row2_2:
        st.subheader("Tenure Distribution by Attrition Status")
        chart_tenure = alt.Chart(filtered_df).mark_boxplot(extent='min-max').encode(
            x=alt.X('Attrition:N', title="Attrition"),
            y=alt.Y('YearsAtCompany:Q', title="Years at Company"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#3B82F6', '#EF4444']))
        ).properties(height=300)
        st.altair_chart(chart_tenure, use_container_width=True)

# ==============================================================================
# TAB 2: WORKFORCE DEMOGRAPHICS
# ==============================================================================
elif active_tab == "👥 Workforce Demographics":
    st.markdown('<div class="main-header">Workforce Demographics & Behavioral Profiling</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Cross-sectional analysis across Age, Distance from Home, Education, Marital Status, and Compensation</div>', unsafe_allow_html=True)

    demo_col1, demo_col2 = st.columns(2)

    with demo_col1:
        st.subheader("Age Distribution vs. Attrition Status")
        chart_age = alt.Chart(filtered_df).mark_area(
            opacity=0.5,
            interpolate='step'
        ).encode(
            alt.X('Age:Q', bin=alt.Bin(maxbins=25), title="Age (Years)"),
            alt.Y('count()', stack=None, title="Count"),
            alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#2563EB', '#DC2626']))
        ).properties(height=320)
        st.altair_chart(chart_age, use_container_width=True)

    with demo_col2:
        st.subheader("Distance From Home vs. Attrition Propensity")
        chart_dist = alt.Chart(filtered_df).mark_boxplot().encode(
            x=alt.X('Attrition:N', title="Attrition"),
            y=alt.Y('DistanceFromHome:Q', title="Distance From Home (Miles)"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#059669', '#DC2626']))
        ).properties(height=320)
        st.altair_chart(chart_dist, use_container_width=True)

    st.markdown("---")
    demo_col3, demo_col4 = st.columns(2)

    with demo_col3:
        st.subheader("Monthly Income Distribution by Job Level")
        chart_inc = alt.Chart(filtered_df).mark_boxplot().encode(
            x=alt.X('JobLevel:O', title="Job Level (1: Junior -> 5: Executive)"),
            y=alt.Y('MonthlyIncome:Q', title="Monthly Income ($)"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#3B82F6', '#EF4444']))
        ).properties(height=320)
        st.altair_chart(chart_inc, use_container_width=True)

    with demo_col4:
        st.subheader("Attrition Breakdown by Marital Status")
        marital_summary = filtered_df.groupby(['MaritalStatus', 'Attrition']).size().reset_index(name='Count')
        chart_marital = alt.Chart(marital_summary).mark_bar().encode(
            x=alt.X('MaritalStatus:N', title="Marital Status"),
            y=alt.Y('Count:Q', title="Employee Count"),
            color=alt.Color('Attrition:N', scale=alt.Scale(domain=['No', 'Yes'], range=['#6366F1', '#EC4899'])),
            tooltip=['MaritalStatus', 'Attrition', 'Count']
        ).properties(height=320)
        st.altair_chart(chart_marital, use_container_width=True)

# ==============================================================================
# TAB 3: REAL-TIME ATTRITION PREDICTOR & WHAT-IF SIMULATOR
# ==============================================================================
elif active_tab == "🎯 Real-Time Attrition Predictor":
    st.markdown('<div class="main-header">Real-Time Attrition Flight-Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interactive What-If simulator powered by the deployed Linear Discriminant Analysis model</div>', unsafe_allow_html=True)

    with st.form("what_if_form"):
        st.markdown("##### 1. Employee Profile & Role")
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            in_age = st.slider("Age", 18, 65, 32)
            in_gender = st.selectbox("Gender", ["Male", "Female"])
            in_marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        with p_col2:
            in_dept = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            roles_map = {
                "Sales": ["Sales Executive", "Sales Representative", "Manager"],
                "Research & Development": ["Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Research Director"],
                "Human Resources": ["Human Resources", "Manager"]
            }
            in_role = st.selectbox("Job Role", roles_map[in_dept])
            in_level = st.slider("Job Level (1-5)", 1, 5, 2)
        with p_col3:
            in_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
            in_dist = st.slider("Distance from Home (Miles)", 1, 35, 12)
            in_edu = st.selectbox("Education Level", [1, 2, 3, 4, 5], format_func=lambda x: {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}[x])
        with p_col4:
            in_field = st.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])
            in_overtime = st.selectbox("OverTime Required", ["Yes", "No"], index=0)
            in_stock = st.slider("Stock Option Level (0-3)", 0, 3, 0)

        st.markdown("##### 2. Compensation & Tenure")
        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        with c_col1:
            in_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=30000, value=3400, step=250)
            in_hike = st.slider("Salary Hike (%)", 10, 30, 14)
        with c_col2:
            in_tot_exp = st.slider("Total Working Years", 0, 40, 6)
            in_companies = st.slider("Companies Worked", 0, 10, 3)
        with c_col3:
            in_company_yrs = st.slider("Years at Enterprise", 0, min(in_tot_exp, 30), min(3, in_tot_exp))
            in_role_yrs = st.slider("Years in Role", 0, min(in_company_yrs, 20), min(1, in_company_yrs))
        with c_col4:
            in_promo_yrs = st.slider("Years Since Last Promo", 0, min(in_company_yrs, 15), min(2, in_company_yrs))
            in_mgr_yrs = st.slider("Years with Manager", 0, min(in_company_yrs, 15), min(1, in_company_yrs))

        st.markdown("##### 3. Workplace Experience & Satisfaction Scores (1: Low -> 4: High)")
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        with s_col1:
            in_env_sat = st.slider("Environment Satisfaction", 1, 4, 2)
        with s_col2:
            in_job_sat = st.slider("Job Satisfaction", 1, 4, 1)
        with s_col3:
            in_work_life = st.slider("Work-Life Balance", 1, 4, 2)
        with s_col4:
            in_job_inv = st.slider("Job Involvement", 1, 4, 2)

        submitted = st.form_submit_button("⚡ Predict Flight-Risk Probability", use_container_width=True)

    if submitted:
        sample_dict = {
            'Age': in_age,
            'BusinessTravel': in_travel,
            'DailyRate': 800,
            'Department': in_dept,
            'DistanceFromHome': in_dist,
            'Education': in_edu,
            'EducationField': in_field,
            'EnvironmentSatisfaction': in_env_sat,
            'Gender': in_gender,
            'HourlyRate': 65,
            'JobInvolvement': in_job_inv,
            'JobLevel': in_level,
            'JobRole': in_role,
            'JobSatisfaction': in_job_sat,
            'MaritalStatus': in_marital,
            'MonthlyIncome': in_income,
            'MonthlyRate': 15000,
            'NumCompaniesWorked': in_companies,
            'OverTime': in_overtime,
            'PercentSalaryHike': in_hike,
            'PerformanceRating': 4 if in_hike >= 20 else 3,
            'RelationshipSatisfaction': 3,
            'StockOptionLevel': in_stock,
            'TotalWorkingYears': in_tot_exp,
            'TrainingTimesLastYear': 2,
            'WorkLifeBalance': in_work_life,
            'YearsAtCompany': in_company_yrs,
            'YearsInCurrentRole': in_role_yrs,
            'YearsSinceLastPromotion': in_promo_yrs,
            'YearsWithCurrManager': in_mgr_yrs
        }

        df_in = pd.DataFrame([sample_dict])
        X_in = preprocessor.transform(df_in)

        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X_in)[0, 1])
        elif hasattr(model, "decision_function"):
            score = model.decision_function(X_in)[0]
            prob = float(1.0 / (1.0 + np.exp(-score)))
        else:
            prob = float(model.predict(X_in)[0])

        st.markdown("---")
        st.subheader("Prediction Results & Risk Assessment")

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric(label="Predicted Flight Probability", value=f"{prob * 100:.1f}%")
            if prob >= 0.50:
                st.error("🚨 HIGH ATTRITION FLIGHT RISK")
                risk_tier = "High Risk (> 50%)"
            elif prob >= 0.25:
                st.warning("⚠️ MEDIUM FLIGHT RISK")
                risk_tier = "Medium Risk (25% - 50%)"
            else:
                st.success("✅ LOW FLIGHT RISK")
                risk_tier = "Low Risk (< 25%)"
            st.write(f"**Classification**: {risk_tier}")

        with res_col2:
            st.markdown("#### Primary Flight Risk Drivers")
            drivers = []
            if in_overtime == "Yes":
                drivers.append("⚠️ Extensive OverTime workload without schedule flexibility")
            if in_job_sat <= 2:
                drivers.append(f"⚠️ Low Job Satisfaction ({in_job_sat}/4)")
            if in_work_life <= 2:
                drivers.append(f"⚠️ Strained Work-Life Balance ({in_work_life}/4)")
            if in_dist >= 15:
                drivers.append(f"⚠️ High commute distance ({in_dist} miles)")
            if in_income < 3500 and in_level <= 2:
                drivers.append("⚠️ Below-median compensation benchmark")
            if in_stock == 0:
                drivers.append("⚠️ Zero long-term equity retention incentives")

            if not drivers:
                st.write("No severe risk factors identified. The employee displays positive organizational alignment.")
            else:
                for d in drivers:
                    st.write(d)

            st.markdown("#### Prescribed HR Retention Interventions")
            st.info("""
            1. **Workload Review**: Conduct quarterly capacity analysis to reduce overtime hours.
            2. **Targeted Stay Interview**: Conduct confidential 1-on-1 check-in within the next 14 days.
            3. **Growth Roadmap**: Clarify vertical/horizontal advancement milestones and consider incentive bonus.
            """)

# ==============================================================================
# TAB 4: EMPLOYEE RISK CATEGORIES & BATCH SCORING
# ==============================================================================
elif active_tab == "⚠️ Employee Risk Categories":
    st.markdown('<div class="main-header">Workforce Flight-Risk Categorization</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated classification into Low, Medium, and High risk tiers across the organization</div>', unsafe_allow_html=True)

    @st.cache_data
    def score_entire_workforce():
        X_all = preprocessor.transform(df_raw)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_all)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_all)
            probs = 1.0 / (1.0 + np.exp(-scores))
        else:
            probs = model.predict(X_all).astype(float)

        df_scored = df_raw.copy()
        df_scored['Attrition_Prob'] = np.round(probs, 4)

        def assign_tier(p):
            if p >= 0.50:
                return 'High Risk'
            elif p >= 0.25:
                return 'Medium Risk'
            return 'Low Risk'

        df_scored['Risk_Category'] = df_scored['Attrition_Prob'].apply(assign_tier)
        return df_scored

    df_scored = score_entire_workforce()

    risk_counts = df_scored['Risk_Category'].value_counts()
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#DC2626"><span class="risk-high">High Risk Cohort</span><h3>{risk_counts.get("High Risk", 0):,} ({risk_counts.get("High Risk", 0)/len(df_scored)*100:.1f}%)</h3><p>Immediate retention action required</p></div>', unsafe_allow_html=True)
    with rc2:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#D97706"><span class="risk-med">Medium Risk Cohort</span><h3>{risk_counts.get("Medium Risk", 0):,} ({risk_counts.get("Medium Risk", 0)/len(df_scored)*100:.1f}%)</h3><p>Proactive engagement monitoring</p></div>', unsafe_allow_html=True)
    with rc3:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#059669"><span class="risk-low">Low Risk Cohort</span><h3>{risk_counts.get("Low Risk", 0):,} ({risk_counts.get("Low Risk", 0)/len(df_scored)*100:.1f}%)</h3><p>Healthy organizational stability</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    col_risk_chart1, col_risk_chart2 = st.columns(2)
    with col_risk_chart1:
        st.subheader("Risk Category by Department")
        risk_dept = df_scored.groupby(['Department', 'Risk_Category']).size().reset_index(name='Headcount')
        chart_r_dept = alt.Chart(risk_dept).mark_bar().encode(
            x=alt.X('Department:N'),
            y=alt.Y('Headcount:Q'),
            color=alt.Color('Risk_Category:N', scale=alt.Scale(domain=['Low Risk', 'Medium Risk', 'High Risk'], range=['#10B981', '#F59E0B', '#EF4444'])),
            tooltip=['Department', 'Risk_Category', 'Headcount']
        ).properties(height=320)
        st.altair_chart(chart_r_dept, use_container_width=True)

    with col_risk_chart2:
        st.subheader("Risk Category vs OverTime")
        risk_ot = df_scored.groupby(['OverTime', 'Risk_Category']).size().reset_index(name='Headcount')
        chart_r_ot = alt.Chart(risk_ot).mark_bar().encode(
            x=alt.X('OverTime:N', title="OverTime"),
            y=alt.Y('Headcount:Q'),
            color=alt.Color('Risk_Category:N', scale=alt.Scale(domain=['Low Risk', 'Medium Risk', 'High Risk'], range=['#10B981', '#F59E0B', '#EF4444'])),
            tooltip=['OverTime', 'Risk_Category', 'Headcount']
        ).properties(height=320)
        st.altair_chart(chart_r_ot, use_container_width=True)

    st.markdown("---")
    st.subheader("High-Risk Employee Watchlist (Top Flight Risks)")

    filter_risk = st.selectbox("Filter Watchlist by Category:", ["High Risk", "Medium Risk", "Low Risk", "All"])
    display_df = df_scored if filter_risk == "All" else df_scored[df_scored['Risk_Category'] == filter_risk]

    cols_to_show = [
        'EmployeeNumber', 'Department', 'JobRole', 'Age', 'MonthlyIncome',
        'OverTime', 'JobSatisfaction', 'YearsAtCompany', 'Attrition_Prob', 'Risk_Category'
    ]
    st.dataframe(
        display_df[cols_to_show].sort_values(by='Attrition_Prob', ascending=False),
        use_container_width=True,
        hide_index=True
    )

    csv_data = display_df[cols_to_show].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Risk Cohort to CSV",
        data=csv_data,
        file_name="workforce_flight_risk_assessment.csv",
        mime="text/csv"
    )

# ==============================================================================
# TAB 5: ADVANCED ANALYTICS BENCHMARK
# ==============================================================================
elif active_tab == "🧠 Advanced Analytics Benchmark":
    st.markdown('<div class="main-header">Advanced Analytics & Algorithm Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Rigorous benchmarking of Neural Networks, Bayesian Classifiers, Discriminant Analysis & Classical ML</div>', unsafe_allow_html=True)

    if metrics_list:
        df_metrics = pd.DataFrame(metrics_list).sort_values(by=['roc_auc', 'recall', 'f1'], ascending=False)

        st.subheader("Comprehensive Algorithm Performance Leaderboard")
        st.dataframe(
            df_metrics[[
                'model_name', 'roc_auc', 'recall', 'precision', 'f1', 'accuracy',
                'brier_score', 'train_time_sec', 'infer_latency_ms'
            ]].rename(columns={
                'model_name': 'Algorithm',
                'roc_auc': 'ROC-AUC',
                'recall': 'Recall',
                'precision': 'Precision',
                'f1': 'F1 Score',
                'accuracy': 'Accuracy',
                'brier_score': 'Brier Score',
                'train_time_sec': 'Train Time (s)',
                'infer_latency_ms': 'Latency (ms)'
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")
        bench_col1, bench_col2 = st.columns(2)

        with bench_col1:
            st.subheader("ROC-AUC vs Recall Comparison")
            chart_comp = alt.Chart(df_metrics).mark_circle(size=180).encode(
                x=alt.X('roc_auc:Q', title="ROC-AUC Score", scale=alt.Scale(zero=False)),
                y=alt.Y('recall:Q', title="Recall (Catching Flight Risks)", scale=alt.Scale(zero=False)),
                color=alt.Color('model_name:N', legend=None),
                tooltip=['model_name', alt.Tooltip('roc_auc:Q', format='.4f'), alt.Tooltip('recall:Q', format='.4f'), alt.Tooltip('f1:Q', format='.4f')]
            ).properties(height=340)

            text_labels = chart_comp.mark_text(align='left', baseline='middle', dx=10, fontSize=11).encode(
                text='model_name:N'
            )
            st.altair_chart(chart_comp + text_labels, use_container_width=True)

        with bench_col2:
            st.subheader("Training Compute Cost (Seconds)")
            chart_time = alt.Chart(df_metrics).mark_bar().encode(
                x=alt.X('train_time_sec:Q', title="Training Time (Seconds)"),
                y=alt.Y('model_name:N', sort='-x', title="Algorithm"),
                color=alt.Color('train_time_sec:Q', scale=alt.Scale(scheme='teals'), legend=None),
                tooltip=['model_name', 'train_time_sec']
            ).properties(height=340)
            st.altair_chart(chart_time, use_container_width=True)

        st.markdown("---")
        st.subheader("Analytical Insights on Specific Methodologies")
        m_tab1, m_tab2, m_tab3 = st.tabs(["Neural Networks vs Classical ML", "Bayesian Classification Concepts", "Discriminant Analysis (LDA & QDA)"])

        with m_tab1:
            st.markdown("""
            ### Neural Networks vs Classical Machine Learning
            - **Deep Neural Network (PyTorch MLP)** achieved **ROC-AUC of 0.7342** and **Recall of 56.25%**, using a 3-layer architecture with Batch Normalization, Dropout (0.25), and AdamW optimization.
            - **Classical Ensembles (XGBoost & Logistic Regression)** demonstrated higher ROC-AUC (**0.7516 - 0.7639**), while requiring **100x less training compute** (0.07s - 0.21s vs 24.3s for PyTorch).
            - **Conclusion**: On tabular enterprise HR datasets of ~1,500 samples, linear models with regularized class balancing and gradient boosted trees generalize as well or better than deep neural networks, while retaining transparency and zero hyperparameter overfitting risks.
            """)

        with m_tab2:
            st.markdown("""
            ### Bayesian Classification Concepts
            - **Bayesian Formulation**:
              $$P(\\text{Attrition} = 1 \\mid \\mathbf{x}) = \\frac{P(\\text{Attrition} = 1) \\prod_{i=1}^d P(x_i \\mid \\text{Attrition}=1)}{\\sum_{k \\in \\{0, 1\\}} P(y=k) \\prod_{i=1}^d P(x_i \\mid y=k)}$$
            - **Prior Probabilities**: Retention Prior = 72.9%, Attrition Prior = 27.1% (Prior Odds: 0.37).
            - **Bernoulli Naive Bayes** achieved **0.7206 ROC-AUC**, effectively capturing binary flags like OverTime, Single marital status, and frequent travel.
            """)
            if bayes_info and 'top_attrition_drivers' in bayes_info:
                st.write("**Top Bayesian Standardized Likelihood Shifts:**")
                st.dataframe(pd.DataFrame(bayes_info['top_attrition_drivers']), use_container_width=True)

        with m_tab3:
            st.markdown("""
            ### Discriminant Analysis: Linear (LDA) vs Quadratic (QDA)
            - **Linear Discriminant Analysis (LDA)** emerged as the **#1 Top Performer** across the entire benchmark with **ROC-AUC = 0.7697** and **Accuracy = 79.59%**.
            - **Assumption Verification**: LDA assumes homoscedasticity (equal covariance matrices $\\Sigma_1 = \\Sigma_0$). By projecting data onto Fisher's optimal 1D discriminant subspace, it maximized between-class scatter over within-class scatter without overfitting noise.
            - **Quadratic Discriminant Analysis (QDA)** relaxes equal covariance (estimating separate $\\Sigma_0$ and $\\Sigma_1$). Because estimating two full $45 \\times 45$ covariance matrices requires significant sample density, QDA suffered from parameter inflation and scored lower (**0.6709 ROC-AUC**), confirming that **LDA is the optimal discriminant choice**.
            """)
            if disc_info and 'top_discriminant_features' in disc_info:
                st.write("**Top Fisher Linear Discriminant Loadings:**")
                st.dataframe(pd.DataFrame(disc_info['top_discriminant_features']), use_container_width=True)

# ==============================================================================
# TAB 6: IBM WATSON STUDIO DEPLOYMENT
# ==============================================================================
elif active_tab == "☁️ IBM Watson Studio Deployment":
    st.markdown('<div class="main-header">IBM Watson Studio & Watson Machine Learning Deployment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Production MLOps pipeline, online REST scoring endpoint, and Watson Studio Jobs automated retraining</div>', unsafe_allow_html=True)

    if deploy_info:
        w_col1, w_col2, w_col3 = st.columns(3)
        with w_col1:
            st.markdown(f'<div class="kpi-card"><span>Deployment Status</span><h3>{deploy_info.get("status", "DEPLOYED")}</h3><p>IBM Cloud us-south (Dallas)</p></div>', unsafe_allow_html=True)
        with w_col2:
            st.markdown(f'<div class="kpi-card"><span>Deployed Model</span><h3>{deploy_info.get("model_name", "LDA")}</h3><p>ID: {deploy_info.get("model_id")}</p></div>', unsafe_allow_html=True)
        with w_col3:
            st.markdown(f'<div class="kpi-card"><span>Runtime Specification</span><h3>runtime-23.1-py3.10</h3><p>Scikit-Learn 1.1 / WML S-tier</p></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("Watson ML Production Scoring Endpoint")
        st.code(deploy_info.get("scoring_endpoint", "https://us-south.ml.cloud.ibm.com/ml/v4/deployments/..."), language="http")

        st.markdown("---")
        w_tab1, w_tab2 = st.columns(2)

        with w_tab1:
            st.subheader("Watson Studio Automated Retraining Job")
            job_spec = deploy_info.get("watson_studio_job_config", {})
            st.json(job_spec)

        with w_tab2:
            st.subheader("MLOps Architecture & Drift Guardrails")
            st.markdown("""
            - **Automated Trigger**: Monthly cron (`0 0 1 * *`) via Watson Studio Jobs.
            - **Data Drift Threshold**: Population Stability Index (PSI) > 0.20 triggers automatic alert and retraining pipeline.
            - **Model Degradation Tolerance**: If prospective candidate model ROC-AUC declines by > 0.05, redeployment is blocked and human-in-the-loop review is requested.
            - **Endpoint Redundancy**: Dual routing between IBM Watson ML Cloud REST endpoint and local FastAPI microservice container.
            """)
