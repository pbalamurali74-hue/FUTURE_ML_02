# 📊 Customer Churn Prediction

End-to-end ML system for predicting customer churn risk with model comparison, explainability and a Streamlit application.

## Highlights
- Logistic Regression, Random Forest and XGBoost benchmarking.
- Feature preprocessing and engineering.
- Accuracy, Precision, Recall and ROC-AUC evaluation.
- XGBoost final model.
- Real-time and batch prediction.
- Feature-importance visualization.
- Power BI business analytics.

## Reported results
| Model | Accuracy | ROC-AUC | Churn Recall |
|---|---:|---:|---:|
| Logistic Regression | ~80.5% | 0.76 | 0.21 |
| Random Forest | ~85.2% | 0.84 | 0.47 |
| **XGBoost** | **86.1%** | **0.87** | **0.53** |

## Architecture
```
Customer Data → Preprocessing → Model Benchmarking → XGBoost
                                               ↓
                                      Churn Probability
                                               ↓
                                      Streamlit Dashboard
```

## Tech Stack
Python • XGBoost • Scikit-Learn • Pandas • Streamlit • Power BI

## Live Demo
https://futureml02-6n7gwjmkst9xsnsnpbpmcq.streamlit.app/

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Future Interns Machine Learning Internship — Task 2**