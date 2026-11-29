"""
Exploratory Data Analysis (EDA) and Feature Dictionary Generation Module.
Analyzes missing values, class distributions, numerical & categorical characteristics,
generates correlation matrices, and saves high-resolution visualizations.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_loader import load_attrition_data, get_feature_types

# Set modern styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.autolayout": True
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def generate_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate comprehensive feature dictionary table with descriptions, types, and business semantics.
    """
    descriptions = {
        "Age": ("Employee current age in years", "Numerical (Discrete)", "18 - 60", "Core demographic variable, career lifecycle indicator"),
        "Attrition": ("Target variable: whether employee departed company", "Categorical (Binary)", "Yes, No", "Primary prediction target for retention interventions"),
        "BusinessTravel": ("Frequency of business-related travel", "Categorical (Ordinal)", "Non-Travel, Travel_Rarely, Travel_Frequently", "Impacts work-life balance and burnout"),
        "DailyRate": ("Daily billing/wage rate of employee ($)", "Numerical (Continuous)", "102 - 1499", "Compensation benchmarking metric"),
        "Department": ("Organizational department unit", "Categorical (Nominal)", "Sales, R&D, Human Resources", "Cross-department cultural and leadership variance"),
        "DistanceFromHome": ("Commute distance from residence to workplace (miles)", "Numerical (Discrete)", "1 - 29", "Commute fatigue factor impacting turnover"),
        "Education": ("Formal education qualification level", "Categorical (Ordinal)", "1 (Below College) to 5 (Doctor)", "Human capital and qualifications baseline"),
        "EducationField": ("Academic discipline of highest degree", "Categorical (Nominal)", "Life Sciences, Medical, Marketing, Technical, Other, HR", "Role-education alignment indicator"),
        "EmployeeCount": ("Record counter constant", "Redundant (Constant)", "1", "Zero variance constant column, excluded from modeling"),
        "EmployeeNumber": ("Unique employee identification identifier", "Redundant (ID)", "1 - 2068", "Arbitrary non-predictive identifier, excluded"),
        "EnvironmentSatisfaction": ("Satisfaction with workplace physical environment", "Categorical (Ordinal)", "1 (Low) - 4 (Very High)", "Psychological and physical safety indicator"),
        "Gender": ("Gender identity", "Categorical (Nominal)", "Female, Male", "Protected attribute for fairness and bias evaluation"),
        "HourlyRate": ("Hourly wage rate ($)", "Numerical (Continuous)", "30 - 100", "Micro compensation structure"),
        "JobInvolvement": ("Degree of personal engagement in current job", "Categorical (Ordinal)", "1 (Low) - 4 (Very High)", "Intrinsic motivation and cultural alignment"),
        "JobLevel": ("Hierarchical career seniority tier", "Categorical (Ordinal)", "1 (Entry) - 5 (Executive)", "Hierarchy level correlated strongly with base income"),
        "JobRole": ("Official designated functional position", "Categorical (Nominal)", "9 distinct roles", "Determines workload, role demands, and market mobility"),
        "JobSatisfaction": ("Overall job fulfillment rating", "Categorical (Ordinal)", "1 (Low) - 4 (Very High)", "Leading indicator of voluntary resignation"),
        "MaritalStatus": ("Marital status category", "Categorical (Nominal)", "Single, Married, Divorced", "Life stage proxy; singles historically exhibit higher mobility"),
        "MonthlyIncome": ("Gross monthly compensation ($)", "Numerical (Continuous)", "1009 - 19999", "Crucial financial retention and market parity factor"),
        "MonthlyRate": ("Monthly billing rate metric ($)", "Numerical (Continuous)", "2094 - 26999", "Internal accounting billing rate"),
        "NumCompaniesWorked": ("Count of past employers prior to current tenure", "Numerical (Discrete)", "0 - 9", "Job-hopping tendency indicator"),
        "Over18": ("Legal majority status confirmation", "Redundant (Constant)", "Y", "Zero variance constant column, excluded"),
        "OverTime": ("Whether employee routinely works overtime", "Categorical (Binary)", "Yes, No", "Direct operational proxy for burnout risk"),
        "PercentSalaryHike": ("Percentage compensation growth in latest cycle (%)", "Numerical (Continuous)", "11% - 25%", "Recognition and incentive adequacy"),
        "PerformanceRating": ("Latest manager performance rating", "Categorical (Ordinal)", "3 (Excellent), 4 (Outstanding)", "Merit performance evaluation baseline"),
        "RelationshipSatisfaction": ("Satisfaction with peer and team relationships", "Categorical (Ordinal)", "1 (Low) - 4 (Very High)", "Social cohesion and workplace psychological safety"),
        "StandardHours": ("Standard expected working hours per pay period", "Redundant (Constant)", "80", "Zero variance constant column, excluded"),
        "StockOptionLevel": ("Employee equity/stock incentive tier", "Categorical (Ordinal)", "0 (None) - 3 (High)", "Financial golden handcuff and wealth creation lever"),
        "TotalWorkingYears": ("Cumulative career professional experience (years)", "Numerical (Discrete)", "0 - 40", "Seniority, domain expertise, and life cycle stage"),
        "TrainingTimesLastYear": ("Professional development training sessions attended", "Numerical (Discrete)", "0 - 6", "Organizational investment in upskilling"),
        "WorkLifeBalance": ("Perceived harmony between work and personal life", "Categorical (Ordinal)", "1 (Bad) - 4 (Best)", "Key wellness indicator preventing resignation"),
        "YearsAtCompany": ("Total tenure years at current organization", "Numerical (Discrete)", "0 - 40", "Organizational loyalty and institutional knowledge"),
        "YearsInCurrentRole": ("Years spent in current functional role", "Numerical (Discrete)", "0 - 18", "Stagnation or mastery indicator"),
        "YearsSinceLastPromotion": ("Years elapsed since latest upward promotion", "Numerical (Discrete)", "0 - 15", "Career velocity and advancement satisfaction"),
        "YearsWithCurrManager": ("Tenure working under current direct reporting line", "Numerical (Discrete)", "0 - 17", "Manager-employee relationship and leadership retention")
    }
    
    records = []
    for col in df.columns:
        desc, ftype, val_range, biz_impact = descriptions.get(
            col, ("HR employee measurement metric", str(df[col].dtype), f"{df[col].nunique()} unique", "HR analytics feature")
        )
        records.append({
            "Feature Name": col,
            "Data Type": str(df[col].dtype),
            "Feature Classification": ftype,
            "Value Range / Domain": val_range,
            "Missing Values": int(df[col].isnull().sum()),
            "Missing Pct (%)": round(df[col].isnull().mean() * 100, 2),
            "Unique Count": int(df[col].nunique()),
            "Description & Business Semantic": desc,
            "Business Impact": biz_impact
        })
        
    feat_df = pd.DataFrame(records)
    feat_df.to_csv(DATA_PROCESSED_DIR / "feature_dictionary.csv", index=False)
    print(f"Feature dictionary generated at: {DATA_PROCESSED_DIR / 'feature_dictionary.csv'}")
    return feat_df

def plot_attrition_distribution(df: pd.DataFrame):
    """
    Plot donut chart + count distribution of target variable Attrition.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    attr_counts = df["Attrition"].value_counts()
    attr_pct = df["Attrition"].value_counts(normalize=True) * 100
    
    # 1. Bar Chart with exact counts and annotations
    colors = ["#2b5c8f", "#d9534f"]
    bars = axes[0].bar(attr_counts.index, attr_counts.values, color=colors, width=0.5, edgecolor="black", linewidth=1.2)
    axes[0].set_title("Employee Attrition Headcount Distribution", weight="bold")
    axes[0].set_ylabel("Number of Employees")
    axes[0].set_xlabel("Attrition Status")
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)
    
    for bar in bars:
        h = bar.get_height()
        pct = (h / len(df)) * 100
        axes[0].text(bar.get_x() + bar.get_width()/2., h + 20, f"{h:,}\n({pct:.1f}%)",
                     ha="center", va="bottom", fontsize=11, weight="bold")
    
    # 2. Donut Chart highlighting class imbalance
    axes[1].pie(
        attr_counts, 
        labels=[f"Retained (No)\n{attr_pct['No']:.1f}%", f"Attrited (Yes)\n{attr_pct['Yes']:.1f}%"],
        colors=colors, 
        startangle=90, 
        wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2),
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    axes[1].set_title("Imbalance Ratio (84% Retained vs 16% Left)", weight="bold")
    
    plt.suptitle("Target Variable Analysis: Employee Attrition Imbalance Baseline", fontsize=16, weight="bold")
    save_path = FIGURES_DIR / "attrition_distribution.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def plot_numerical_distributions(df: pd.DataFrame):
    """
    Plot distributions of critical numerical features stratified by Attrition.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    features = [
        ("Age", "Employee Age (Years)", axes[0, 0]),
        ("MonthlyIncome", "Monthly Income ($)", axes[0, 1]),
        ("TotalWorkingYears", "Total Career Working Years", axes[1, 0]),
        ("YearsAtCompany", "Tenure at Company (Years)", axes[1, 1])
    ]
    
    for col, label, ax in features:
        sns.kdeplot(data=df, x=col, hue="Attrition", common_norm=False, fill=True, 
                    palette={"No": "#2b5c8f", "Yes": "#d9534f"}, alpha=0.4, ax=ax, linewidth=2)
        ax.set_title(f"Distribution of {label} by Attrition", weight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Kernel Density")
        
        # Add median lines
        med_no = df[df["Attrition"] == "No"][col].median()
        med_yes = df[df["Attrition"] == "Yes"][col].median()
        ax.axvline(med_no, color="#2b5c8f", linestyle="--", alpha=0.8, label=f"Median Retained: {med_no:.1f}")
        ax.axvline(med_yes, color="#d9534f", linestyle=":", alpha=0.8, label=f"Median Attrited: {med_yes:.1f}")
        ax.legend()
        
    plt.suptitle("Exploratory Continuous Feature Distributions Stratified by Attrition", fontsize=16, weight="bold")
    save_path = FIGURES_DIR / "numerical_distributions.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def plot_correlation_matrix(df: pd.DataFrame):
    """
    Generate Pearson correlation heatmap across numerical variables and binary Attrition.
    """
    df_corr = df.copy()
    df_corr["Attrition_Binary"] = df_corr["Attrition"].apply(lambda x: 1 if x == "Yes" else 0)
    
    redundant = ["EmployeeCount", "EmployeeNumber", "StandardHours"]
    num_cols = [c for c in df_corr.select_dtypes(include=[np.number]).columns if c not in redundant]
    
    corr = df_corr[num_cols].corr()
    
    # Sort features by correlation magnitude with Attrition_Binary
    target_corr = corr["Attrition_Binary"].abs().sort_values(ascending=False)
    top_features = target_corr.index[:16] # top 16 features for readability
    
    sub_corr = corr.loc[top_features, top_features]
    
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(sub_corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        sub_corr, 
        mask=mask, 
        cmap=cmap, 
        vmax=0.8, 
        vmin=-0.8, 
        center=0,
        square=True, 
        linewidths=.8, 
        cbar_kws={"shrink": .8, "label": "Pearson Correlation Coefficient"},
        annot=True, 
        fmt=".2f",
        annot_kws={"size": 9}
    )
    plt.title("Correlation Matrix Heatmap: Top Features Correlated with Attrition", fontsize=15, weight="bold", pad=20)
    save_path = FIGURES_DIR / "correlation_matrix.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def plot_categorical_attrition_rates(df: pd.DataFrame):
    """
    Plot attrition rates across key business categorical features: OverTime, Department, JobRole, and WorkLifeBalance.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    cats = [
        ("OverTime", "OverTime Status", axes[0, 0]),
        ("Department", "Department Unit", axes[0, 1]),
        ("WorkLifeBalance", "Work-Life Balance Rating (1=Low, 4=Best)", axes[1, 0]),
        ("JobRole", "Job Role", axes[1, 1])
    ]
    
    for col, title, ax in cats:
        rate = df.groupby(col)["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).reset_index(name="Attrition_Rate")
        rate = rate.sort_values(by="Attrition_Rate", ascending=False)
        
        bars = ax.barh(rate[col].astype(str), rate["Attrition_Rate"], color="#3f88c5", edgecolor="black", alpha=0.85)
        ax.set_title(f"Attrition Rate by {title}", weight="bold")
        ax.set_xlabel("Attrition Rate (%)")
        ax.axvline(16.12, color="red", linestyle="--", linewidth=1.5, label="Overall Org Average (16.1%)")
        ax.grid(axis="x", linestyle="--", alpha=0.6)
        
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.8, bar.get_y() + bar.get_height()/2., f"{w:.1f}%",
                    va="center", ha="left", fontsize=10, weight="bold")
        ax.legend(loc="lower right")
        
    plt.suptitle("Attrition Rate Disparities Across Critical HR Operational Dimensions", fontsize=16, weight="bold")
    save_path = FIGURES_DIR / "categorical_attrition_rates.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def plot_tenure_income_attrition(df: pd.DataFrame):
    """
    Plot bivariate interaction of Monthly Income vs Years at Company colored by Attrition.
    """
    plt.figure(figsize=(12, 7))
    sns.scatterplot(
        data=df, 
        x="YearsAtCompany", 
        y="MonthlyIncome", 
        hue="Attrition", 
        palette={"No": "#2b5c8f", "Yes": "#d9534f"},
        alpha=0.7, 
        s=60,
        style="Attrition"
    )
    plt.title("Employee Retention Dynamics: Monthly Income vs Tenure at Company", fontsize=14, weight="bold")
    plt.xlabel("Years at Company (Tenure)")
    plt.ylabel("Monthly Income ($)")
    plt.axhline(df[df["Attrition"] == "Yes"]["MonthlyIncome"].median(), color="#d9534f", linestyle=":", label="Median Attrited Income ($3,202)")
    plt.axhline(df[df["Attrition"] == "No"]["MonthlyIncome"].median(), color="#2b5c8f", linestyle="--", label="Median Retained Income ($5,204)")
    plt.legend(title="Attrition Status")
    
    save_path = FIGURES_DIR / "tenure_income_attrition.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")

def run_eda_pipeline():
    """
    Execute full exploratory data analysis suite.
    """
    print("Executing EDA pipeline...")
    df = load_attrition_data()
    
    print("\n--- Basic Dataset Statistics ---")
    print(f"Total Rows: {df.shape[0]}")
    print(f"Total Features: {df.shape[1]}")
    print(f"Total Missing Values: {df.isnull().sum().sum()}")
    
    generate_feature_dictionary(df)
    plot_attrition_distribution(df)
    plot_numerical_distributions(df)
    plot_correlation_matrix(df)
    plot_categorical_attrition_rates(df)
    plot_tenure_income_attrition(df)
    print("\nEDA Pipeline finished successfully! All figures and data products generated.")

if __name__ == "__main__":
    run_eda_pipeline()
