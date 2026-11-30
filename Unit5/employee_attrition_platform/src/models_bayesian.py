"""
Bayesian Classification Models and Probabilistic Analysis for Employee Attrition.
Explores:
- Gaussian Naive Bayes (continuous likelihoods)
- Bernoulli Naive Bayes
- Posterior Odds and Log-Likelihood Ratio Analysis (Bayes Theorem application)
"""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, BernoulliNB

def get_bayesian_models():
    models = {
        'Gaussian Naive Bayes': GaussianNB(var_smoothing=1e-2),
        'Bernoulli Naive Bayes': BernoulliNB(alpha=1.0)
    }
    return models

class BayesianOddsAnalyzer:
    """
    Computes prior odds, likelihood ratios, and posterior odds updates based on Bayes' theorem:
    Posterior Odds = Prior Odds * Bayes Factor (Likelihood Ratio)
    """
    def __init__(self, model: GaussianNB, feature_names: list):
        self.model = model
        self.feature_names = feature_names

    def analyze_feature_diagnostics(self):
        # Class 0: Retention, Class 1: Attrition
        prior_retention = self.model.class_prior_[0]
        prior_attrition = self.model.class_prior_[1]
        prior_odds = prior_attrition / (prior_retention + 1e-9)

        # Means and variances for each class
        theta_0 = self.model.theta_[0]  # mean class 0
        theta_1 = self.model.theta_[1]  # mean class 1
        var_0 = self.model.var_[0]
        var_1 = self.model.var_[1]

        # Mahalanobis / standardized mean difference between classes
        std_diff = (theta_1 - theta_0) / np.sqrt(0.5 * (var_0 + var_1))

        df_diagnostics = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean_Retained': theta_0,
            'Mean_Attrited': theta_1,
            'Standardized_Shift': std_diff,
            'Attrition_Signal_Direction': np.where(std_diff > 0, 'Increases Attrition', 'Decreases Attrition')
        }).sort_values(by='Standardized_Shift', key=abs, ascending=False)

        summary = {
            'prior_attrition_rate': float(prior_attrition),
            'prior_odds': float(prior_odds),
            'top_attrition_drivers': df_diagnostics.head(10).to_dict(orient='records')
        }
        return df_diagnostics, summary
