# # 1. IMPORT LIBRARIES 
# # ----------------------

import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 2. LOAD DATASET
# --------------------

df = pd.read_csv("data/Student_Performance_Dataset.csv")
print(f"Dataset shape: {df.shape}")  # rows, columns

# 3. PLAN THE EXPERIMENT - Separate training and testing data
# ----------------------------------------------------------------

# Separate the features (x) and target (y)
X = df.drop(columns=["Student_ID", "Final_Percentage", "Performance_Level", "Pass_Fail"])

y = df["Pass_Fail"]

# 4. SPLIT TRAINING AND TESTING DATA
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Keep copies of the original, unprocessed features
X_train_raw = X_train.copy()
X_test_raw = X_test.copy()

# 5. EXPLORATORY DATA ANALYSIS
# -------------------------------

# Examine the shape of the training data
print("\nTraining data shape:")
print(X_train.shape)                             # Displays the number of rows and columns

# Examine the data types and non-null values
print("\nTraining data information:")            
X_train.info()                                   # Displays column names, data types and non-null counts

# Examine summary statistics
print("\nTraining data summary statistics:")
print(X_train.describe(include="all")) 

# 6. ANALYSE NUMERICAL VARIABLE DISTRIBUTIONS USING HISTOGRAMS
# ----------------------------------------------------------------

# Histogram of Age
plt.figure(figsize=(6,4))                              # Sets the graph size
plt.hist(
    X_train["Age"], 
    bins=[13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5], 
    edgecolor="black")                                 # Creates the histogram using Age column, divides ages into 6 groups, adds borders to bars
plt.title("Distribution of Student Ages")              # Adds title
plt.xlabel("Age")
plt.ylabel("Frequency")                                # Label the axes
plt.show()  

# Histogram of Class
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Class"],
    bins=[8.5, 9.5, 10.5, 11.5, 12.5],
    edgecolor="black"
)
plt.title("Distribution of Student Classes")
plt.xlabel("Class")
plt.ylabel("Frequency")
plt.show() 

# Histogram of study hours per day
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Study_Hours_Per_Day"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Daily Study Hours")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Frequency")
plt.show() 

# Histogram of Attendance Percentage
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Attendance_Percentage"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Student Attendance")
plt.xlabel("Attendance Percentage")
plt.ylabel("Frequency")
plt.show() 

# Histogram of Maths Scores
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Math_Score"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Student Maths Scores")
plt.xlabel("Maths Score")
plt.ylabel("Frequency")
plt.show() 

# Histogram of Science Scores
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Science_Score"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Student Science Scores")
plt.xlabel("Science Score")
plt.ylabel("Frequency")
plt.show() 

# Histogram of English Scores
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["English_Score"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Student English Scores")
plt.xlabel("English Score")
plt.ylabel("Frequency")
plt.show() 

# Histogram of Previous Year Scores
plt.figure(figsize=(6, 4))
plt.hist(
    X_train["Previous_Year_Score"],
    bins=10,
    edgecolor="black"
)
plt.title("Distribution of Students Previous Year Scores")
plt.xlabel("Previous Year Score")
plt.ylabel("Frequency")
plt.show() 

# 7. USE BOX PLOTS TO INVESTIGATE SPREAD AND POTENTIAL OUTLIERS
# ----------------------------------------------------------------

# Age - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Age"], vert=False)
plt.title("Box Plot of Student Ages")
plt.xlabel("Age")
plt.yticks([])
plt.show()

# Class - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Class"], vert=False)
plt.title("Box Plot of Student Classes")
plt.xlabel("Class")
plt.yticks([])
plt.show()

# Study Hours Per Day - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Study_Hours_Per_Day"], vert=False)
plt.title("Box Plot of Daily Study Hours")
plt.xlabel("Study Hours Per Day")
plt.yticks([])
plt.show()

# Attendance Percentage - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Attendance_Percentage"], vert=False)
plt.title("Box Plot of Student Attendance")
plt.xlabel("Attendance Percentage")
plt.yticks([])
plt.show()

# Maths Scores - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Math_Score"], vert=False)
plt.title("Box Plot of Students Maths Scores")
plt.xlabel("Maths Scores")
plt.yticks([])
plt.show()

# Science Scores - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Science_Score"], vert=False)
plt.title("Box Plot of Students Science Scores")
plt.xlabel("Science Scores")
plt.yticks([])
plt.show()

# English Scores - Box plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["English_Score"], vert=False)
plt.title("Box Plot of Student English Scores")
plt.xlabel("English Score")
plt.yticks([])
plt.show()

# Previous Year Score - Box Plot
plt.figure(figsize=(6,4))
plt.boxplot(X_train["Previous_Year_Score"], vert=False)
plt.title("Box Plot of Student Previous Years Score")
plt.xlabel("Previous year Score")
plt.yticks([])
plt.show()

# 8. ANALYSE CATEGORICAL VARIABLES USING FREQUENCY TABLES AND BAR CHARTS
# -----------------------------------------------------------------------

# Gender - Frequency table
print("\nGender Frequency Table:")
print(X_train["Gender"].value_counts())            # Selects gender column and counts how many times each catgory appears

# Gender - Bar chart
plt.figure(figsize=(6,4))
X_train["Gender"].value_counts().plot(kind="bar", edgecolor="black")

plt.title("Distribution of Students Gender")
plt.xlabel("Gender")
plt.ylabel("Frequency")
plt.xticks(rotation=0)                        # category labels stay horizontal
plt.show() 

# Parental Education - Frequency table
print("\nParental Education Frequency Table")
print(X_train["Parental_Education"].value_counts())


# Parental Education - Bar chart
plt.figure(figsize=(6, 4))
X_train["Parental_Education"].value_counts().plot(kind="bar", edgecolor="black")

plt.title("Distribution of Parental Education")
plt.xlabel("Parental Education")
plt.ylabel("Frequency")
plt.xticks(rotation=0)
plt.show() 

# Internet Access - Frequency table
print("\nInternet Access Frequency Table")
print(X_train["Internet_Access"].value_counts())


# Internet Access - Bar chart
plt.figure(figsize=(6, 4))
X_train["Internet_Access"].value_counts().plot(kind="bar", edgecolor="black")

plt.title("Distribution of Internet Access")
plt.xlabel("Internet Access")
plt.ylabel("Frequency")
plt.xticks(rotation=0)
plt.show() 

# Extracurricular Activities - Frequency Table
print("\nExtracurricular Activities Frequency Table")
print(X_train["Extracurricular_Activities"].value_counts())


# Extracurricular Activities - Bar chart
plt.figure(figsize=(6, 4))
X_train["Extracurricular_Activities"].value_counts().plot(kind="bar", edgecolor="black")

plt.title("Distribution of Extracurricular Activities")
plt.xlabel("Extracurrcular Activities")
plt.ylabel("Frequency")
plt.xticks(rotation=0)
plt.show() 

# 9. INVESTIGATE THE DISTRIBUTION OF THE TARGET VARIABLE
# -----------------------------------------------------------

# Target variable - Frequency table
print("\nTarget variable Frequency Table:")
print(y_train.value_counts())                             # contains target values for 4000 training students.                                        # identifies how mnay students passed and how many failed.

# Targest variable - Percentages
print("\nTarget variable percentages:")
print(y_train.value_counts(normalize=True) * 100) 

# Targest variable - Bar chart
plt.figure(figsize=(6,4))
y_train.value_counts().plot(kind="bar", edgecolor="black")

plt.title("Distribution of Students Pass and Fail outcomes")
plt.xlabel("Pass/Fail")
plt.ylabel("Frequency")
plt.xticks(rotation=0)
plt.show()

# 10. COMPARE IMPORTANT FEATURES ACROSS TARGET CLASSES
# -------------------------------------------------------

# Create a temporary DataFrame containing study hours and target
study_data = X_train[["Study_Hours_Per_Day"]].copy()
study_data["Pass_Fail"] = y_train

# Create a box plot comparing study hours across target classes
plt.figure(figsize=(6,4))

study_data.boxplot(
    column="Study_Hours_Per_Day",
    by="Pass_Fail"
)

plt.title("Daily Study Hours by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("Study Hours Per Day")
plt.show()


# Create a temporary DataFrame containing Attendance Percentages
attendance_data = X_train[["Attendance_Percentage"]].copy()
attendance_data["Pass_Fail"] = y_train

# Create a box plot comparing Attendance Percentage across target classes
plt.figure(figsize=(6,4))

attendance_data.boxplot(
    column="Attendance_Percentage",
    by="Pass_Fail"
)

plt.title("Attendance Percentage by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("Attendance Percentage")
plt.show()


# Create a temporary DataFrame containing Students Maths Scores
Maths_data = X_train[["Math_Score"]].copy()
Maths_data["Pass_Fail"] = y_train

# Create a box plot comparing Maths Scores across target classes
plt.figure(figsize=(6,4))

Maths_data.boxplot(
    column="Math_Score",
    by="Pass_Fail"
)

plt.title("Maths Score by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("Maths Score")
plt.show()


# Create a temporary DataFrame containing Students Science Scores
Science_data = X_train[["Science_Score"]].copy()
Science_data["Pass_Fail"] = y_train

# Create a box plot comparing Science Scores across target classes
plt.figure(figsize=(6,4))

Science_data.boxplot(
    column="Science_Score",
    by="Pass_Fail"
)

plt.title("Science Score by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("Science Score")
plt.show()


# Create a temporary DataFrame containing Students English Scores
english_data = X_train[["English_Score"]].copy()
english_data["Pass_Fail"] = y_train

# Create a box plot comparing English Scores across target classes
plt.figure(figsize=(6,4))

english_data.boxplot(
    column="English_Score",
    by="Pass_Fail"
)

plt.title("English Score by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("English Score")
plt.show()


# Create a temporary DataFrame containing Students Previous Years Scores
Previous_Year_data = X_train[["Previous_Year_Score"]].copy()
Previous_Year_data["Pass_Fail"] = y_train

# Create a box plot comparing Previous Years Scores across target classes
plt.figure(figsize=(6,4))

Previous_Year_data.boxplot(
    column="Previous_Year_Score",
    by="Pass_Fail"
)

plt.title("Previous Years Score by Pass/Fail Outcomes")
plt.suptitle("")
plt.xlabel("Pass/Fail")
plt.ylabel("Previous Years Score")
plt.show()


# Compare Gender across target classes
print("\nGender vs Pass/Fail:")
print(pd.crosstab(X_train["Gender"], y_train)) 

# Compare Parental Education across target classes
print("\nParental Education vs Pass/Fail:")
print(pd.crosstab(X_train["Parental_Education"], y_train)) 

# Compare Internet Access across target classes
print("\nInternet Access vs Pass/Fail:")
print(pd.crosstab(X_train["Internet_Access"], y_train))

# Compare Extracurricular Activities across target classes
print("\nExtracurricular Activities vs Pass/Fail:")
print(pd.crosstab(X_train["Extracurricular_Activities"], y_train))

# 11. INVESTIGATE CORRELATIONS BETWEEN RELEVANT NUMERICAL VARIABLES
# -------------------------------------------------------------------------

# Create DataFrame containing only numerical features
numerical_data = X_train.select_dtypes(include=["int64", "float64"])

# Display the numerical features
print("\nNumerical features:")
print(numerical_data.columns.tolist()) 

# Calculate Pearson correlation coefficient between each pair of numerical feature
correlation_matrix = numerical_data.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.to_string())              # to_string() displays entire data frame without shortnening the columns


# Create a correlation heatmap
plt.figure(figsize=(10, 8))

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)      # Displays corr matrix as heatmap

plt.colorbar(label="Correlation Coefficient")                        # Correlation scale

plt.xticks(                                                          # Feature name
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)

plt.yticks(                                                         # Feature name
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.show()

# 12. EXPLORE RELATIONSHIPS BETWEEN FEATURES USING APPROPRIATE PLOTS
# ------------------------------------------------------------------------

# Study Hours vs Maths Score - Scatter Graph
plt.figure(figsize=(7,5))

plt.scatter(
    X_train["Study_Hours_Per_Day"],
    X_train["Math_Score"]
)

plt.title("Relationship between Daily Study Hours and Maths Scores")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Maths Score")
plt.show()

# Science Scores vs English Scores - Scatter Graph
plt.figure(figsize=(7,5))

plt.scatter(
    X_train["Science_Score"],
    X_train["English_Score"]
)

plt.title("Relationship between Science Scores and English Scores")
plt.xlabel("Science Scores")
plt.ylabel("English Scores")
plt.show()

# Science Scores vs Maths Scores - Scatter Graph
plt.figure(figsize=(7,5))

plt.scatter(
    X_train["Science_Score"],
    X_train["Math_Score"]
)

plt.title("Relationship between Science Scores and Maths Scores")
plt.xlabel("Science Scores")
plt.ylabel("Maths Scores")
plt.show()

# Previous Year Scores vs Maths Scores - Scatter Graph
plt.figure(figsize=(7,5))

plt.scatter(
    X_train["Previous_Year_Score"],
    X_train["Math_Score"]
)

plt.title("Relationship between Previous Year Scores and Maths Scores")
plt.xlabel("Previous Year Scores")
plt.ylabel("Maths Scores")
plt.show()






























