# Student Pass/Fail Predictions using Machine Learning Algorithms

# Project Overview
# -----------------------

The aim of the investigation was for supervised machine learning to predict whether a student passes or fails based on their backgrounds and study-related characteristics.

Four machine learning algorithms were selected for evaluation. These were Logistic Regression, K-Nearest Neighbours, Decision Tree and Random Forest.

# Dataset
# -------------

This investigation uses the Student Performance Dataset retrieved from Kaggle.

5,000 records
16 columns
Target variable: Pass_Fail
Licence: CC0: Public Domain Licence

The dataset had attributes of StudentId, Age, Gender, Class, Study hours per day, Attendence percentage, Parental education, Internet access, Extracurricular activities, Maths Score, Science Score, English Score, Previous Year Score, Final Percentage, Performance Level, Pass/Fail.

3 columns were excluded:

    1. StudentID -> unique identifier, doesen't provide any information
    2. Final_Percentage -> Contributes to data leakage
    3. Performance_Level -> COntributes to data leakage

# Repository Structure
# -----------------------

Student_Performance_Prediction/
|
|----- data/
|      |----- Student_Performance_Dataset.csv
|
|----- src/
|      |----- data_inspection.py
|      |----- eda.py
|      |----- evaluation.py
|      |----- modelling.py
|      |----- preprocessing.py
|
|----- README.md
|
|
|----- requirements.txt

# Technologies and Libraries
# -----------------------------

This project was conducted using Python and libraries such as Pandas, Matplotlib and Scikit-learn were imported.

Pandas -> Dataset loading, manipulation and analysis
Matplotlib -> Data visualisation
Scikit-learn -> Data preprocessing techniques, ML models, cross-validation, hypoerparameter tuning and model evaluation

# Installation and Setup
# --------------------------

## 1. Clone the repository

git clone https://github.com/minuissac17/CMP6202-coursework-.git 

## 2. Navigate to the project directory

cd CMP602-coursework-

## 3. Install the required libraries

pip install -r requirements.txt

## 4. Run the Python scripts

python src/data_inspection.py
python src/eda.py
python src/preprocessing.py
python src/modelling.py
python src/evaluation.py

## 5. Machine Learning Methodology
# -----------------------------------

4 ML Algorithms were investigated:

    1. Logistic Regression
    2. K-Nearest Neighbours
    3. Decision Tree
    4. Random Forest 

Dummy classifier was also used as a baseline model.

## 6. Data Preprocessing
# --------------------------

80/20 stratified train-test split
One-hot encoding
Standard scaling

## 7. Model Training and Tuning
# --------------------------------

Stratified 5-fold cross validation
GridSearchCV

## 8. Evaluation Metrics
# --------------------------

Accuracy
Precision
Recall
F1-Score
Confusion matrices

## 9. Results
# ---------------

Logistic Regression -> 99.3% accuracy, 93.8% f1-score

KNN -> 96.1% accuracy, 49% f1-score

Decision Tree -> 98.5% accuracy, 85% f1-score

Random Forest -> 98.2% accuracy, 84% f1-score

## 10. Best Performing Model
# ------------------------------

Logistic Regression achieved the strongest performance.

Accuracy -> 99.3%
Fail Precision -> 88.3%
Fail Recall -> 100%
Fail f1-score -> 93.8%


