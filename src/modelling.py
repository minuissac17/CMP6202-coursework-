# 1. IMPORT LIBRARIES
# -------------------

import pandas as pd 
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from preprocessing import (X_train, X_test, y_train, y_test, scaled_preprocessor, unscaled_preprocessor)
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix) 

# 2. LOAD DATASET
# -------------------

df = pd.read_csv("data/Student_Performance_Dataset.csv")

# 3. CHECK TARGET DISTRIBUTION IN TRAINING AND TESTING DATA
# ------------------------------------------------------------
print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)         # Expected: 94.7%

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)          # Expected: 5.3%

# 4. BASELINE MODEL
# -------------------

# Create a baseline model that always predicts the majoirty class
baseline_model = DummyClassifier(strategy="most_frequent")

# Train the baseline model
baseline_model.fit(X_train, y_train)

# Make predictions using the test data
baseline_predictions = baseline_model.predict(X_test)


# Calculate accuracy
baseline_accuracy = accuracy_score(y_test, baseline_predictions)

print("Baseline Model Accuracy:", baseline_accuracy)

# Display classification report
print("\nBaseline Classification Report:")
print(classification_report(y_test, baseline_predictions, zero_division=0))

# Display confusion matrix
print("\nBaseline Confusion Matrix:")
print(confusion_matrix(y_test, baseline_predictions))

# 5. LOGISTIC REGRESSION MODEL 
# -----------------------------------

# Create a pipeline containing preprocessing and the model
logistic_pipeline = Pipeline([
    ("preprocessing", scaled_preprocessor),
    ("model", LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    ))
])

# Train the model using the training data
logistic_pipeline.fit(X_train, y_train)

# Make predictions using the held-out testing data
logistic_predictions = logistic_pipeline.predict(X_test)

# Evaluate the model
logistic_accuracy = accuracy_score(y_test, logistic_predictions)

print("\nLogistic Regression Accuracy:", logistic_accuracy)

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, logistic_predictions, zero_division=0))

print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, logistic_predictions))



# 6. K-NEAREST NEIGHBOURS (KNN) MODEL 
# ------------------------------------------

# Create a pipeline containing preprocessing and KNN
knn_pipeline = Pipeline([
    ("preprocessing", scaled_preprocessor),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

# Train the model using the training data
knn_pipeline.fit(X_train, y_train)

# Make predictions using the held-out testing data
knn_predictions = knn_pipeline.predict(X_test)

# Evaluate the model
knn_accuracy = accuracy_score(y_test, knn_predictions)

print("\nKNN Accuracy:", knn_accuracy)

print("\nKNN Classification Report:")
print(classification_report(y_test, knn_predictions, zero_division=0))

print("\nKNN Confusion Matrix:")
print(confusion_matrix(y_test, knn_predictions))



# 7. DECISION TREE MODEL 
# -------------------------------

# Create a pipeline containing preprocessing and Decision Tree
decision_tree_pipeline = Pipeline([
    ("preprocessing", unscaled_preprocessor),
    ("model", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

# Train the model using the training data
decision_tree_pipeline.fit(X_train, y_train)

# Make predictions using the held-out testing data
decision_tree_predictions = decision_tree_pipeline.predict(X_test)

# Evaluate the model
decision_tree_accuracy = accuracy_score(y_test, decision_tree_predictions)

print("\nDecision Tree Accuracy:", decision_tree_accuracy)

print("\nDecision Tree Classification Report:")
print(classification_report(y_test, decision_tree_predictions, zero_division=0))

print("\nDecision Tree Confusion Matrix:")
print(confusion_matrix(y_test, decision_tree_predictions))



# 8. RANDOM FOREST MODEL 
# ----------------------------

# Create a pipeline containing preprocessing and Random Forest
random_forest_pipeline = Pipeline([
    ("preprocessing", unscaled_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ))
])

# Train the model using the training data
random_forest_pipeline.fit(X_train, y_train)

# Make predictions using the held-out testing data
random_forest_predictions = random_forest_pipeline.predict(X_test)

# Evaluate the model
random_forest_accuracy = accuracy_score(y_test, random_forest_predictions)

print("\nRandom Forest Accuracy:", random_forest_accuracy)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, random_forest_predictions, zero_division=0))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, random_forest_predictions))

# 9. Cross-validation 
# -----------------------------

# Create 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits = 5,
    shuffle = True,
    random_state = 42
)

# Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "fail_precision": make_scorer(
        precision_score, pos_label="Fail", zero_division=0
    ),
    "fail_recall": make_scorer(
        recall_score, pos_label="Fail", zero_division=0
    ),
    "fail_f1": make_scorer(
        f1_score, pos_label="Fail", zero_division=0
    )
}

# Store all models for comparison
models = {
    "Baseline": baseline_model,
    "Logistic Regression": logistic_pipeline,
    "KNN": knn_pipeline,
    "Decision Tree": decision_tree_pipeline,
    "Random Forest": random_forest_pipeline
}

# Run cross-validation on training data
for name, model in models.items():

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    print(f"\n{name} Cross-Validation Results")

    print("Mean Accuracy:", results["test_accuracy"].mean())
    print("Mean Fail Precision:", results["test_fail_precision"].mean())
    print("Mean Fail Recall:", results["test_fail_recall"].mean())
    print("Mean Fail F1-score:", results["test_fail_f1"].mean())

# 10. TUNING
# ---------------


# Use Fail-class F1-score to compare hyperparameter combinations
tuning_scorer = make_scorer(
    f1_score,
    pos_label="Fail",
    zero_division=0
)

# 11. DEFINE HYPERPARAMETER OPTIONS FOR EACH MODEL
# -------------------------------------------------------

param_grids = {

    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10, 100]
    },

    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"]
    },

    "Decision Tree": {
        "model__max_depth": [None, 5, 10, 15, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4]
    },

    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2]
    }
}

# Store the best tuned models
best_models = {}

# Store the best hyperparameter settings
best_parameters = {}

# Tune each model using GridSearchCV
for name, model in models.items():

    # Skip the baseline model
    if name == "Baseline":
        continue

    print(f"\nTuning {name}...")

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        scoring=tuning_scorer,
        cv=cv,
        n_jobs=-1
    )

    # Train and evaluate using training data only
    grid_search.fit(X_train, y_train)

    # Store the best model and parameters
    best_models[name] = grid_search.best_estimator_
    best_parameters[name] = grid_search.best_params_

    print("Best Parameters:", grid_search.best_params_)
    print("Best Fail F1-score:", grid_search.best_score_)

# 12. EVALUATE TUNED MODELS ON TEST DATA 
# ------------------------------------------

for name, model in best_models.items():

    # Make predictions using the untouched test data
    predictions = model.predict(X_test_raw)

    print(f"\n{name} Tuned Model Results")

    print("Accuracy:", accuracy_score(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))











