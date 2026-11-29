"""
Data preprocessing, encoding, and train-test splitting pipeline for Employee Attrition Platform.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DROP_COLUMNS = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']

CATEGORICAL_COLUMNS = [
    'BusinessTravel',
    'Department',
    'EducationField',
    'Gender',
    'JobRole',
    'MaritalStatus',
    'OverTime'
]

NUMERICAL_COLUMNS = [
    'Age',
    'DailyRate',
    'DistanceFromHome',
    'Education',
    'EnvironmentSatisfaction',
    'HourlyRate',
    'JobInvolvement',
    'JobLevel',
    'JobSatisfaction',
    'MonthlyIncome',
    'MonthlyRate',
    'NumCompaniesWorked',
    'PercentSalaryHike',
    'PerformanceRating',
    'RelationshipSatisfaction',
    'StockOptionLevel',
    'TotalWorkingYears',
    'TrainingTimesLastYear',
    'WorkLifeBalance',
    'YearsAtCompany',
    'YearsInCurrentRole',
    'YearsSinceLastPromotion',
    'YearsWithCurrManager'
]

TARGET_COLUMN = 'Attrition'

class AttritionPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.dummy_columns = None
        self.feature_columns = None
        self.fitted = False

    def fit(self, df: pd.DataFrame):
        data = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors='ignore')
        if TARGET_COLUMN in data.columns:
            data = data.drop(columns=[TARGET_COLUMN])

        # One-hot encode categorical features
        df_encoded = pd.get_dummies(data, columns=CATEGORICAL_COLUMNS, drop_first=True)
        self.feature_columns = list(df_encoded.columns)

        # Scale all numeric/dummy features
        self.scaler.fit(df_encoded[self.feature_columns])
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Preprocessor has not been fitted yet.")

        data = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors='ignore')
        if TARGET_COLUMN in data.columns:
            data = data.drop(columns=[TARGET_COLUMN])

        df_encoded = pd.get_dummies(data, columns=[c for c in CATEGORICAL_COLUMNS if c in data.columns], drop_first=True)

        # Align with fitted feature columns
        for col in self.feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        df_aligned = df_encoded[self.feature_columns]

        return self.scaler.transform(df_aligned)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)

    def save(self, filepath: str):
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str):
        return joblib.load(filepath)

def load_and_prepare_data(csv_path: str, test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)

    # Clean target
    y = df[TARGET_COLUMN].map({'Yes': 1, 'No': 0}).values

    preprocessor = AttritionPreprocessor()
    X_raw = df.drop(columns=[TARGET_COLUMN])
    preprocessor.fit(X_raw)
    X = preprocessor.transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return df, X_train, X_test, y_train, y_test, preprocessor
