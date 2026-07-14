# AI-ML-Engineering-Advanced-Internship-Tasks

# Customer Churn Prediction using Scikit-learn Pipeline
Objective

Develop a reusable end-to-end machine learning pipeline to predict customer churn using the Telco Customer Churn dataset. The project integrates data preprocessing, model training, hyperparameter tuning, evaluation, and model persistence into a production-ready workflow.

Methodology / Approach
Loaded and explored the Telco Customer Churn dataset.
Removed unnecessary columns and handled missing values.
Applied preprocessing using SimpleImputer, StandardScaler, OneHotEncoder, and ColumnTransformer.
Built reusable machine learning pipelines using Scikit-learn's Pipeline API.
Trained Logistic Regression and Random Forest classifiers.
Optimized both models using GridSearchCV.
Evaluated model performance using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
Exported the trained pipelines using joblib for future deployment.
Key Results / Observations
Dataset contains 7,043 customer records and 21 features.
Logistic Regression achieved 80.55% test accuracy with best parameters:
C = 0.01
solver = 'liblinear'
Random Forest achieved approximately 80% test accuracy with best parameters:
n_estimators = 200
max_depth = 10
min_samples_split = 5
Logistic Regression slightly outperformed Random Forest while maintaining balanced precision and recall.
The complete pipeline was successfully saved using joblib, making it reusable without repeating preprocessing or retraining.
Technologies Used
Python
Pandas
NumPy
Scikit-learn
Joblib
Jupyter Notebook
