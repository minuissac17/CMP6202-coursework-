# 1. IMPORT LIBRARIES
# ---------------------

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

# 2. LOAD THE STUDENT PERFORMANCE DATASET
# ---------------------------------------
df = pd.read_csv("data/Student_Performance_Dataset.csv")

# 3. PLAN THE EXPERIMENT - Separate training and testing data
# ----------------------------------------------------------------

# Separate the features (x) and target (y)
X = df.drop(columns=["Student_ID", "Final_Percentage", "Performance_Level", "Pass_Fail"])

y = df["Pass_Fail"]

# 4. SPLIT DATA INTO TRAINING AND TESTING SETS
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. CHECK TARGET DISTRIBUTION IN TRAINING AND TESTING SETS
# --------------------------------------------------------------

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)         # Expected: 94.7%

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)          # Expected: 5.3%

# 6. IDENTIFY FEATURE TYPES
# ------------------------------

# Create DataFrame containing only numerical features
numerical_data = X_train.select_dtypes(include=["int64", "float64"])

# Display the numerical features
print("\nNumerical features:")
print(numerical_data.columns.tolist()) 

# 7. SCALE NUMERICAL FEATURES IF REQUIRED BY THE SELECTED ALGORITHMS
# ------------------------------------------------------------------------

# Identify numerical features
numerical_columns = [
    "Age",
    "Class",
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "Math_Score",
    "Science_Score",
    "English_Score",
    "Previous_Year_Score"
]

# Initalise StandardScaler
scaler = StandardScaler()                        # Creates the scaling tool

# Create copies of the original datasets
X_train_scaled = X_train.copy()                 # Keep original training/testing data
X_test_scaled = X_test.copy() 

# Fit and transform training data
X_train_scaled[numerical_columns] = scaler.fit_transform(                   # Learns mean and SD and scales training data
    X_train[numerical_columns] 
)

# Fit and transform testing data
X_test_scaled[numerical_columns] = scaler.transform(                        # Applies same scaling to testing data
    X_test[numerical_columns]
)

# Display scaled testing data:
print("\nScaled testing data:")
print(X_test_scaled.head())

# Numerical feature stats
print("\nScaled training data:")
print(X_train_scaled[numerical_columns].describe())

# Datset shapes
print("\nTraining data shape:")
print(X_train_scaled.shape)

print("\nTesting data shape:")
print(X_test_scaled.shape) 

# 8. IDENTIFY CATEGORICAL FEATURES
# ---------------------------------

categorical_columns = [
    "Gender",
    "Parental_Education",
    "Internet_Access",
    "Extracurricular_Activities"
]


# 9. CREATE PREPROCESSING TRANSFORMERS
# -------------------------------------

# Preprocessing for Logistic Regression and KNN
scaled_preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

# Preprocessing for Decision Tree and Random Forest
unscaled_preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", "passthrough", numerical_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

print("\nScaled and unscaled preprocessing transformers created successfully.")