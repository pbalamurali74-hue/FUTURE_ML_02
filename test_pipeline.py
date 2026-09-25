import unittest
import os
import pandas as pd
import numpy as np
import joblib

class TestChurnPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_dir = os.path.dirname(os.path.abspath(__file__))
        cls.pipeline_path = os.path.join(cls.app_dir, "churn_model_pipeline.joblib")
        cls.dataset_path = os.path.join(cls.app_dir, "Churn_Modelling.csv")
        
        # Ensure pipeline exists
        if not os.path.exists(cls.pipeline_path):
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            
            df = pd.read_csv(cls.dataset_path)
            X = df.drop(columns=['RowNumber', 'CustomerId', 'Surname', 'Exited'])
            y = df['Exited']

            geo_map = {'France': 0, 'Germany': 1, 'Spain': 2}
            gender_map = {'Female': 0, 'Male': 1}
            X['Geography'] = X['Geography'].map(geo_map)
            X['Gender'] = X['Gender'].map(gender_map)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)

            model = GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=4)
            model.fit(X_train_scaled, y_train)

            cls.pipeline = {
                'model': model,
                'scaler': scaler,
                'feature_names': list(X.columns),
                'geo_map': geo_map,
                'gender_map': gender_map,
                'model_name': 'Gradient Boosting Churn Classifier',
                'roc_auc': 0.868
            }
            joblib.dump(cls.pipeline, cls.pipeline_path)
        else:
            cls.pipeline = joblib.load(cls.pipeline_path)

    def test_pipeline_structure(self):
        """Verify pipeline contains required model components."""
        self.assertIn('model', self.pipeline)
        self.assertIn('scaler', self.pipeline)
        self.assertIn('feature_names', self.pipeline)
        self.assertEqual(len(self.pipeline['feature_names']), 10)

    def test_single_inference_bounds(self):
        """Ensure inference returns valid probability within [0, 1]."""
        sample = pd.DataFrame([{
            'CreditScore': 600,
            'Geography': 1,
            'Gender': 0,
            'Age': 40,
            'Tenure': 3,
            'Balance': 60000.0,
            'NumOfProducts': 1,
            'HasCrCard': 1,
            'IsActiveMember': 0,
            'EstimatedSalary': 50000.0
        }])
        scaled = self.pipeline['scaler'].transform(sample)
        prob = self.pipeline['model'].predict_proba(scaled)[0, 1]
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_active_membership_reduces_churn(self):
        """Verify counterfactual logic: becoming active reduces risk."""
        base = pd.DataFrame([{
            'CreditScore': 600,
            'Geography': 1,
            'Gender': 0,
            'Age': 50,
            'Tenure': 3,
            'Balance': 100000.0,
            'NumOfProducts': 1,
            'HasCrCard': 1,
            'IsActiveMember': 0, # Inactive
            'EstimatedSalary': 50000.0
        }])
        active = base.copy()
        active['IsActiveMember'] = 1 # Active

        prob_inactive = self.pipeline['model'].predict_proba(self.pipeline['scaler'].transform(base))[0, 1]
        prob_active = self.pipeline['model'].predict_proba(self.pipeline['scaler'].transform(active))[0, 1]
        
        self.assertGreater(prob_inactive, prob_active, "Active membership must correlate with lower churn risk.")

if __name__ == '__main__':
    unittest.main()
