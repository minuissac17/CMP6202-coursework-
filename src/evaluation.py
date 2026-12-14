# 1. IMPORT LIBRARIES
# ---------------------

import pandas as pd 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from modelling import best_models, X_test, y_test

# 2. GENERATE PREDICTIONS
# --------------------------

predictions = {}

for name, model in best.models.items():

    predictions[name] = model.predict(X_test)

print("\nPredictions generated for all tuned models.")

# 3. Calculate evaluation metrics
# ------------------------------------------

final_accuracy = accuracy_score(y_test, final_predictions)

final_precision = precision_score(
    y_test, final_predictions,
    pos_label = "Fail",
    zero_division = 0
)

final_recall = recall_score(
    y_test, final_predictions,
    pos_label = "Fail",
    zero_division = 0
)

final_f1 = f1_score(
    y_test, final_predictions,
    pos_label = "Fail",
    zero_division = 0
)

# Display results
print("\n--- Final Logistic Regression Evaluation ---")

print("Accuracy: ", final_accuracy)
print("Fail Precision:", final_precision)
print("Fail Recall:", final_recall)
print("Fail F1-score:", final_f1)

print("\nClassification Report:")
print(classification_report(y_test, final_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, final_predictions))

# 4. ERROR ANALYSIS
# ---------------------

# Copy of test features
error_analysis = X_test.copy()

# Actual and predicted classificiations
error_analysis["Actual"] = y_test
error_analysis["Predicted"] = final_predictions

# Identify incorrectly classified observations
misclassified = error_analysis[
    error_analysis["Actual"] != error_analysis["Predicted"]
]

# Display results
print("\n--- FULL MISCLASSIFIED OBSERVATIONS ---")
print(misclassified.to_string())

# Count different types of errors
print("\n--- Error counts")
print(misclassified["Actual"].value_counts())


# Identify students who actually passed and were correctly predicted
correctly_classified_pass = error_analysis[
    (error_analysis["Actual"] == "Pass") &
    (error_analysis["Predicted"] == "Pass")
]

# Select numerical features for comparison
numerical_features = [
    "Age",
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "Math_Score",
    "Science_Score",
    "English_Score",
    "Previous_Year_Score"
]

# Compare average values
print("\n--- NUMERICAL FEATURE COMPARISON ---")

print("\nMisclassified Pass Students:")
print(misclassified[numerical_features].mean().round(2))

print("\nCorrectly Classified Pass Students:")
print(correctly_classified_pass[numerical_features].mean().round(2))

