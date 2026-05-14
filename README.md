# 🏥 Diabetes Prediction: End-to-End ML Pipeline

This repository contains a **production-ready** machine learning system designed to predict diabetes with high reliability. Unlike standard flat-script projects, this implementation focuses on **Modularity**, **Reproducibility**, and **Scalability** using Scikit-Learn's Pipeline architecture.

## 🌟 Key Highlights
* **Modular Architecture:** Decoupled components for data loading, preprocessing, training, and evaluation.
* **Custom Scikit-Learn Transformers:** Implementation of `OutlierCapper` (Z-score based) and `FeatureEngineeringDiabetes` for specialized data handling.
* **Automated Preprocessing:** Handles missing value imputation, log-transformation for skewed features, and interaction term creation automatically.
* **Optimization:** Systematic hyperparameter tuning via `GridSearchCV`.

## 📂 Project Structure
```text
├── data/                   # Raw and processed datasets
├── models/                 # Serialized model (.pkl) files
├── notebooks/              # Exploratory Data Analysis (EDA) & prototyping
├── src/                    # Source code directory
│   ├── data_loader.py      # Data ingestion & initial cleaning
│   ├── pipeline.py         # Custom transformers & full pipeline definition
│   ├── train.py            # Model training & optimization logic
│   └── evaluate.py         # Performance reporting & visualization
└── README.md 
```

## 🛠️ **Technical Deep Dive**
1. **Custom Feature Engineering**
The pipeline doesn't just scale data; it creates meaningful insights. We implemented a custom transformer that calculates the interaction between Glucose and BMI, as research suggests their combined effect is a stronger predictor than each individually.

2. **Robust Outlier Handling**
Using our `OutlierCapper`, the system automatically identifies and clips values beyond 3 standard deviations, ensuring the Logistic Regression model remains stable and isn't skewed by extreme noise.

3. **Pipeline Flow**
`Data Loading` ➔ `Zero-to-NaN Conversion` ➔ `Log Transformation (Skewed Features)` ➔ `Outlier Clipping` ➔ `Feature Engineering` ➔ `Standard Scaling` ➔ `Logistic Regression`

## 🚀 **Getting Started**
* Prerequisites
    * Python 3.10+

    * Pandas, NumPy, Scikit-Learn, Joblib, Matplotlib, Seaborn

## **Installation**
1. Clone the repository:

Bash```
git clone [https://github.com/MostafaMahmoud/diabetes-prediction-pipeline.git](https://github.com/MostafaMahmoud/diabetes-prediction-pipeline.git)    ```
2. Install dependencies:

Bash ```
pip install -r requirements.txt ```
3. Running the Project
To train the model and find the best hyperparameters:

Bash ```
python src/train.py ```
4. To evaluate the saved model on test data:

Bash```
python src/evaluate.py```
***
## 📊 Model Evaluation

The model was evaluated using a confusion matrix to visualize the performance:

<p align="center">
  <img src="Reports\ConfusionMatrix.png" alt="Confusion Matrix" width="500">
</p>

As shown above, the model successfully distinguishes between the two classes...
The model currently achieves robust performance metrics (Accuracy, Precision, and Recall) displayed via a Confusion Matrix and a detailed Classification Report upon running the evaluation script.

### Author: **Mostafa Mahmoud**

CS & Data Science Student | Linked-In : https://www.linkedin.com/in/mostafa-hamad-4914292a8/