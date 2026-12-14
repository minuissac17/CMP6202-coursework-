# 1. IMPORT LIBRARIES AND LOAD DATASET
# -------------------------------------

import pandas as pd 

# 2. LOAD THE DATASET
# -------------------------------------
df = pd.read_csv("data/Student_Performance_Dataset.csv")

# 3. INITIAL DATA INSPECTION
# ----------------------------

print(df.shape)  # rows, columns

print(df.columns)  # column names

print(df.head()) # first 5 records

print(df.dtypes) # data types of columns


# 4. CHECK FOR MISSING VALUES
# ----------------------------

print("\nTotal missing values:")
print(df.isnull().sum().sum()) # missing values

# 5. CHECK FOR DUPLICATE VALUES
# ----------------------------

print("\nNumber of duplicates:")
print(df.duplicated().sum()) # duplicate values

# 6. INSPECT CATEGORICAL COLUMNS
# ----------------------------------

# # Select all columns that contain categorical/text data
categorical_columns = df.select_dtypes(include=["object", "str"]).columns 
# # Display the names of the categorical columns
print(categorical_columns)


# # Loop through each categorical column in the dataset
for column in categorical_columns:

    print(f"\n--- {column} ---")  # Display the name of column

    print("Unique Values: ")  # Display every unique value in column
    print(df[column].unique())
    
    print(f"\nCategory frequencies: ")  # Count how many times each unique value appears.
    print(df[column].value_counts())

# 7. NUMERICAL DESCRIPTIVE STATISTICS
# ----------------------------------

print(df.describe().to_string()) # statistics for all numerical values


