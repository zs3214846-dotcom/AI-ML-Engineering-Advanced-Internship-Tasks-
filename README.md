# AI-ML-Engineering-Advanced-Internship-Tasks

## Task1: News Topic Classifier Using BERT

## Objective

Develop a transformer-based News Topic Classification system using the pre-trained **BERT (bert-base-uncased)** model and the **AG News Dataset**. The project integrates text preprocessing, tokenization, model fine-tuning, evaluation, model persistence, and deployment into a complete NLP workflow.

## Methodology / Approach

* Loaded and explored the AG News dataset from Hugging Face Datasets.
* Preprocessed and tokenized news headlines using the **BERT tokenizer**.
* Converted the dataset into PyTorch format for model training.
* Fine-tuned the pre-trained **bert-base-uncased** model using the Hugging Face Transformers library.
* Evaluated the model using **Accuracy** and **Weighted F1-score**.
* Saved the trained model and tokenizer for future use.
* Deployed the model using **Gradio** for real-time news topic classification.

## Key Results / Observations

* Dataset contains **120,000 training samples** and **7,600 testing samples**.
* A subset of **5,000 training samples** and **1,000 testing samples** was used to reduce training time.
* The model successfully classified news headlines into four categories:

  * World
  * Sports
  * Business
  * Science & Technology
* The fine-tuned BERT model achieved high **Accuracy** and **Weighted F1-score** on the test dataset.
* The trained model and tokenizer were successfully saved and reused for prediction.
* The Gradio interface enabled users to classify custom news headlines through an interactive web application.

## Technologies Used

* Python
* Hugging Face Transformers
* Hugging Face Datasets
* PyTorch
* NumPy
* Pandas
* Scikit-learn
* Evaluate
* Gradio
* Jupyter Notebook


# Task 2: Customer Churn Prediction using Scikit-learn Pipeline

## Objective

Develop a reusable end-to-end machine learning pipeline to predict customer churn using the Telco Customer Churn dataset. The project integrates data preprocessing, model training, hyperparameter tuning, evaluation, and model persistence into a production-ready workflow.

## Methodology / Approach

* Loaded and explored the Telco Customer Churn dataset.
* Removed unnecessary columns and handled missing values.
* Applied preprocessing using **SimpleImputer**, **StandardScaler**, **OneHotEncoder**, and **ColumnTransformer**.
* Built reusable machine learning pipelines using Scikit-learn's **Pipeline API**.
* Trained **Logistic Regression** and **Random Forest** classifiers.
* Optimized both models using **GridSearchCV**.
* Evaluated model performance using **Accuracy, Precision, Recall, F1-Score,** and **Confusion Matrix**.
* Exported the trained pipelines using **joblib** for future deployment.

## Key Results / Observations

* Dataset contains **7,043 customer records** and **21 features**.
* Logistic Regression achieved **80.55%** test accuracy with the best parameters:

  * **C = 0.01**
  * **solver = 'liblinear'**
* Random Forest achieved approximately **80%** test accuracy with the best parameters:

  * **n_estimators = 200**
  * **max_depth = 10**
  * **min_samples_split = 5**
* Logistic Regression slightly outperformed Random Forest while maintaining balanced precision and recall.
* The complete machine learning pipeline was successfully saved using **joblib**, making it reusable without repeating preprocessing or retraining.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Jupyter Notebook
