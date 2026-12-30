
# Student Academic Performance and Risk Prediction System

## 1. Project Overview

The Student Academic Performance and Risk Prediction System is a machine learning-based application developed to analyse student academic information and predict their expected final scores and academic support requirements.

The system uses attendance, study hours, internal marks, assignment completion and previous academic grades to generate predictions.

It provides an interactive dashboard developed using Streamlit to help educators understand student performance.

## 2. Objectives

- Analyse student academic performance.
- Predict student final examination scores.
- Identify students who may need academic support.
- Compare different machine learning algorithms.
- Display results through an interactive dashboard.
- Support educators in making informed decisions.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- VS Code

## 4. Dataset Description

The dataset contains 3,500 student records and 8 columns.

### Input Features

| Feature | Description |
|---|---|
| attendance_pct | Student attendance percentage |
| study_hours_week | Weekly study hours |
| internal_marks_pct | Internal examination marks |
| assignment_completion_pct | Assignment completion percentage |
| previous_grade_pct | Previous academic grade |

### Target Variables

| Target | Description |
|---|---|
| final_score | Predicted final academic score |
| needs_support | Academic support classification |

The student record ID is used for record identification and is not included as a model input.

## 5. Machine Learning Algorithms

### Regression Algorithms

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. KNN Regressor

### Classification Algorithms

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbours (KNN)

## 6. Model Evaluation

### Regression Results

| Model | MAE | RMSE | R2 Score |
|---|---:|---:|---:|
| Linear Regression | 6.3668 | 8.0077 | 0.5901 |
| Decision Tree | 7.6576 | 9.6572 | 0.4039 |
| Random Forest | 6.4743 | 8.1652 | 0.5738 |
| KNN | 6.8655 | 8.6006 | 0.5272 |

**Best Regression Model:** Linear Regression.

### Classification Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.43% | 48% | 84.38% | 61.19% |
| Random Forest | 81.71% | 50% | 69.53% | 58.17% |
| KNN | 85.71% | 63.73% | 50.78% | 56.52% |
| Decision Tree | 74.29% | 39.08% | 72.66% | 50.82% |

**Selected Classification Model:** Logistic Regression, based on its higher recall and F1 score.

## 7. Project Structure

```text
Student_Performance_prediction/
│
├── dataset/
│   └── 02_student_performance.csv
│
├── models/
│   ├── linear_regression_regressor.pkl
│   ├── logistic_regression.pkl
│   ├── knn.pkl
│   ├── decision_tree.pkl
│   └── random_forest.pkl
│
├── outputs/
│   ├── classification_comparison.csv
│   ├── regression_comparison.csv
│   └── processed_data.pkl
│
├── 01_data_inspection.py
├── 02_eda.py
├── 03_preprocessing.py
├── 04_linear_regression.py
├── 05_classification_models.py
├── 06_regression_models.py
├── 07_test_prediction.py
├── 08_app.py
├── requirements.txt
└── README.md
```

## 8. Installation and Execution

### Step 1: Install Python Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 2: Run Data Inspection

```bash
python 01_data_inspection.py
```

### Step 3: Perform Exploratory Data Analysis

```bash
python 02_eda.py
```

### Step 4: Preprocess Dataset

```bash
python 03_preprocessing.py
```

### Step 5: Train Regression Model

```bash
python 04_linear_regression.py
```

### Step 6: Train Classification Models

```bash
python 05_classification_models.py
```

### Step 7: Compare Regression Models

```bash
python 06_regression_models.py
```

### Step 8: Test Prediction

```bash
python 07_test_prediction.py
```

### Step 9: Launch Dashboard

```bash
python -m streamlit run 08_app.py
```

## 9. Dashboard Features

The application contains three main sections:

### Overview
- Total student records.
- Average final score.
- Student support distribution.
- Final score distribution.
- Dataset preview.

### Student Prediction
- Enter student academic details.
- Predict expected final score.
- Generate academic support indicator.
- Display input indicators.

### Model Performance
- Classification model comparison.
- Regression model comparison.
- Performance metrics and charts.

## 10. Limitations and Responsible Use

- Predictions depend on the quality and characteristics of the available dataset.
- The dataset does not contain timestamps to independently verify feature availability at prediction time.
- The origin and exact definition of the `needs_support` target should be documented before real-world deployment.
- The current application is a prototype and does not implement authentication or role-based access.
- Model predictions must be reviewed by authorised educators.
- Predictions should not be used as permanent student labels or for automatic academic progression decisions.

## 11. Conclusion

The Student Academic Performance and Risk Prediction System demonstrates how machine learning can be used to analyse student academic data, estimate final scores and identify potential academic support requirements.

The application combines regression, classification and an interactive Streamlit dashboard to provide useful insights for educational decision-making.

The system is intended to assist educators and not replace human judgement.
