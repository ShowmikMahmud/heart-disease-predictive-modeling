# Heart Disease Diagnostic & Predictive Modeling

A machine learning pipeline built to analyze clinical patient data, uncover underlying patient sub-groups via unsupervised clustering, and predict heart disease severity using supervised classification models.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShowmikMahmud/heart-disease-predictive-modeling/blob/main/CSE422project.ipynb)

## Project Highlights
- **Data Wrangling & Preprocessing:** Cleaned and preprocessed a 920-record clinical heart disease dataset containing extensive missing values. Managed multi-class targets and applied One-Hot Encoding to high-cardinality categorical variables.
- **Feature Engineering & Dimensionality Reduction:** Standardized numeric features to eliminate magnitude bias and applied Principal Component Analysis (PCA) to reduce a 20-dimensional feature space into 2 key dimensions for visualization.
- **Unsupervised Clustering:** Implemented and evaluated K-Means Clustering ($k=3$) on the processed feature space to identify underlying sub-groups of cardiac patients.
- **Supervised Classification & Benchmarking:** Built, tuned, and compared three supervised classifiers:
  - **K-Nearest Neighbors (KNN)**
  - **Decision Trees**
  - **Multilayer Perceptron (MLP)**

## Evaluation & Results
- Evaluated models using **Precision, Recall, F1-Score, Confusion Matrices, and ROC/AUC curves**.
- Achieved an **ROC-AUC score of up to 0.95** (KNN) for Class 0 (No Heart Disease) predictions.

## Tech Stack
- **Language:** Python
- **Libraries & Tools:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn, Google Colab
