"""Reusable preprocessing components for the Employee Attrition project.

Pipeline order
    1. impute        - median / most-frequent imputation (fit on training data only)
    2. cap           - IQR winsorisation of skewed numeric columns
    3. features      - derived HR features
    4. encode_scale  - scaling, ordinal/binary/one-hot encoding
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "Attrition"
ID_COL = "EmployeeNumber"

# ---- raw column groups -------------------------------------------------------
CONT_NUM = ["Age", "DailyRate", "DistanceFromHome", "HourlyRate", "MonthlyIncome", "MonthlyRate",
            "NumCompaniesWorked", "PercentSalaryHike", "TotalWorkingYears", "TrainingTimesLastYear",
            "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]
ORD_NUM = ["Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel", "JobSatisfaction",
           "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "WorkLifeBalance"]
BINARY_CAT = ["Gender", "OverTime"]
ORDINAL_CAT = ["BusinessTravel"]
NOMINAL_CAT = ["Department", "EducationField", "JobRole", "MaritalStatus"]
TRAVEL_ORDER = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

CAP_COLS = ["MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
            "YearsSinceLastPromotion", "YearsWithCurrManager"]

# ---- derived features --------------------------------------------------------
DERIVED_CONT = ["IncomePerJobLevel", "TenureRatio", "AvgYearsPerCompany", "PromotionGapRatio",
                "ManagerStability", "SatisfactionIndex", "CommuteTravelBurden"]
DERIVED_FLAGS = ["OvertimeLowSatisfaction", "AgeGroup", "TenureBand"]


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorise columns to [Q1 - k*IQR, Q3 + k*IQR]; bounds are learned on training data only."""

    def __init__(self, columns=None, factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):
        self.cols_ = list(self.columns) if self.columns else list(X.columns)
        q1, q3 = X[self.cols_].quantile(0.25), X[self.cols_].quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c] = X[c].astype(float).clip(self.lower_[c], self.upper_[c])
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds derived HR features (stateless, so fit() learns nothing)."""

    TRAVEL_MAP = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["IncomePerJobLevel"] = X["MonthlyIncome"] / X["JobLevel"].clip(lower=1)
        X["TenureRatio"] = X["YearsAtCompany"] / (X["TotalWorkingYears"] + 1)
        X["AvgYearsPerCompany"] = X["TotalWorkingYears"] / (X["NumCompaniesWorked"] + 1)
        X["PromotionGapRatio"] = X["YearsSinceLastPromotion"] / (X["YearsAtCompany"] + 1)
        X["ManagerStability"] = X["YearsWithCurrManager"] / (X["YearsAtCompany"] + 1)
        sat_cols = ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
        X["SatisfactionIndex"] = X[sat_cols].astype(float).mean(axis=1)
        travel = X["BusinessTravel"].map(self.TRAVEL_MAP).astype(float).fillna(1)
        X["CommuteTravelBurden"] = X["DistanceFromHome"] * travel
        overtime = (X["OverTime"] == "Yes").astype(int)
        X["OvertimeLowSatisfaction"] = ((overtime == 1) & (X["SatisfactionIndex"] < 2.5)).astype(int)
        X["AgeGroup"] = pd.cut(X["Age"].clip(18, 65), [0, 29, 39, 49, 200], labels=False).astype(int)
        X["TenureBand"] = pd.cut(X["YearsAtCompany"].clip(0, 60), [-1, 1, 5, 10, 200], labels=False).astype(int)
        return X


def build_pipeline():
    imputer = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), CONT_NUM),
         ("ord", SimpleImputer(strategy="most_frequent"), ORD_NUM),
         ("cat", SimpleImputer(strategy="most_frequent"), BINARY_CAT + ORDINAL_CAT + NOMINAL_CAT)],
        remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")

    encode_scale = ColumnTransformer(
        [("scale", StandardScaler(), CONT_NUM + DERIVED_CONT),
         ("travel", OrdinalEncoder(categories=[TRAVEL_ORDER], handle_unknown="use_encoded_value",
                                   unknown_value=-1), ORDINAL_CAT),
         ("binary", OrdinalEncoder(categories=[["Female", "Male"], ["No", "Yes"]],
                                   handle_unknown="use_encoded_value", unknown_value=-1), BINARY_CAT),
         ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_CAT),
         ("passthrough", "passthrough", ORD_NUM + DERIVED_FLAGS)],
        remainder="drop", verbose_feature_names_out=False).set_output(transform="pandas")

    return Pipeline([("impute", imputer),
                     ("cap", IQRCapper(columns=CAP_COLS)),
                     ("features", FeatureEngineer()),
                     ("encode_scale", encode_scale)])
