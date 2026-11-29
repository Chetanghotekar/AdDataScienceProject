"""
Discriminant Analysis for Employee Attrition:
- Linear Discriminant Analysis (LDA) with Fisher subspace projection
- Quadratic Discriminant Analysis (QDA) with relaxed covariance structure
"""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

def get_discriminant_models():
    models = {
        'Linear Discriminant Analysis (LDA)': LinearDiscriminantAnalysis(solver='svd', store_covariance=True),
        'Quadratic Discriminant Analysis (QDA)': QuadraticDiscriminantAnalysis(reg_param=0.1, store_covariance=True)
    }
    return models

class DiscriminantSubspaceAnalyzer:
    """
    Extracts Fisher's discriminant axes, class separation metrics, and feature loadings.
    """
    def __init__(self, lda_model: LinearDiscriminantAnalysis, feature_names: list):
        self.lda_model = lda_model
        self.feature_names = feature_names

    def get_fisher_discriminant_loadings(self):
        # Coefficients of linear discriminant function
        coefs = self.lda_model.coef_[0]
        df_loadings = pd.DataFrame({
            'Feature': self.feature_names,
            'Discriminant_Coefficient': coefs,
            'Absolute_Impact': np.abs(coefs)
        }).sort_values(by='Absolute_Impact', ascending=False)

        explained_var = getattr(self.lda_model, 'explained_variance_ratio_', [1.0])
        summary = {
            'explained_variance_ratio': float(explained_var[0]) if len(explained_var) > 0 else 1.0,
            'top_discriminant_features': df_loadings.head(10).to_dict(orient='records')
        }
        return df_loadings, summary
