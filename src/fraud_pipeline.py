# ==========================================
# 5. THE ADVANCED PIPELINE (SMOTE + XGBoost)
# Architecture: OOP Wrapper for Robust Fraud Detection
# Upgrade: Uses Synthetic Data (SMOTE) and Gradient Boosting (XGBoost)
# ==========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score

class FraudPipeline:
    """
    Advanced Fraud Detection Engine.
    Integrates SMOTE for class balancing and XGBoost for high-performance classification.
    """

    def __init__(self):
        # The Brain: XGBoost (Optimized for speed and performance)
        self.model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.smote = SMOTE(random_state=42) # The Generator
        self.data: pd.DataFrame = None
        self.X_test = None
        self.y_test = None

    def ingest(self, filepath: str):
        """Step 1: Ingest Data"""
        self.data = pd.read_csv(filepath)
        print(f"✅ Data Ingested. Total Rows: {len(self.data)}")

    def process_and_train(self):
        """
        Step 2 & 3 Combined: Feature Engineering -> Balancing -> Training
        Note: We ONLY apply SMOTE to the training set, never the test set.
        """
        # 1. Separate Features and Target
        X = self.data.drop('Class', axis=1)
        y = self.data['Class']

        # 2. Split FIRST (Critical: Never leak synthetic data into the test set)
        X_train, self.X_test, y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. Apply SMOTE (The "AI Artist")
        print("⚙️  Generating synthetic fraud cases using SMOTE...")
        X_train_smote, y_train_smote = self.smote.fit_resample(X_train, y_train)
        print(f"   Original Training Count: {len(y_train)} (Imbalanced)")
        print(f"   New SMOTE Training Count: {len(y_train_smote)} (Perfectly Balanced)")

        # 4. Train XGBoost
        print("🧠 Training XGBoost Model...")
        self.model.fit(X_train_smote, y_train_smote)
        print("✅ Training Complete.")

    def evaluate(self):
        """Step 4: Architect's Diagnostics"""
        preds = self.model.predict(self.X_test)
        
        # Key Metrics
        acc = accuracy_score(self.y_test, preds)
        rec = recall_score(self.y_test, preds) # Recall is king in Fraud (Did we catch them?)
        
        print("\n=== SYSTEM PERFORMANCE REPORT ===")
        print(f"Model Accuracy: {acc:.2%}")
        print(f"Fraud Recall (Sensitivity): {rec:.2%} (The most important number)")
        print("\nDetailed Report:")
        print(classification_report(self.y_test, preds))

        # Visuals
        plt.figure(figsize=(6,4))
        sns.heatmap(confusion_matrix(self.y_test, preds), annot=True, fmt='d', cmap='Oranges')
        plt.title(f'XGBoost + SMOTE Results\nCaught Fraud Cases: {rec:.1%}')
        plt.show()

# ==========================================
# EXECUTION LAYER
# ==========================================

# Initialize and Run
pipeline = FraudPipeline()
pipeline.ingest('/kaggle/input/creditcardfraud/creditcard.csv')
pipeline.process_and_train()
pipeline.evaluate()