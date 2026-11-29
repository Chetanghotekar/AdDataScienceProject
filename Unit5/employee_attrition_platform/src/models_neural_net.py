"""
Neural Network Architectures for Employee Attrition Prediction:
- Scikit-Learn Multi-Layer Perceptron (MLPClassifier)
- PyTorch Deep Multi-Layer Perceptron (PyTorch MLP with BatchNorm & Dropout)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.neural_network import MLPClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

class PyTorchMLPArchitecture(nn.Module):
    def __init__(self, input_dim: int, hidden_layers=(64, 32, 16), dropout_rate=0.25):
        super(PyTorchMLPArchitecture, self).__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

class PyTorchAttritionClassifier(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn compatible wrapper for the PyTorch Deep MLP architecture.
    """
    def __init__(self, hidden_layers=(64, 32, 16), lr=0.003, epochs=60, batch_size=32, dropout=0.25, pos_weight=2.5):
        self.hidden_layers = hidden_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.pos_weight = pos_weight
        self.model = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = PyTorchMLPArchitecture(input_dim=X.shape[1], hidden_layers=self.hidden_layers, dropout_rate=self.dropout)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight))
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_y)
            scheduler.step(epoch_loss / len(X))

        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            logits = self.model(X_t)
            probs = torch.sigmoid(logits).numpy()
            probs_0 = 1.0 - probs
            return np.column_stack([probs_0, probs])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)

def get_neural_models(input_dim: int, pos_weight=2.5):
    models = {
        'Deep Neural Network (PyTorch MLP)': PyTorchAttritionClassifier(
            hidden_layers=(64, 32, 16),
            lr=0.003,
            epochs=60,
            batch_size=32,
            dropout=0.25,
            pos_weight=pos_weight
        ),
        'Scikit-Learn MLP Classifier': MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.01,
            batch_size=32,
            max_iter=300,
            random_state=42
        )
    }
    return models
