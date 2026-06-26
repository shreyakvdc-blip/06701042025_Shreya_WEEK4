#answer1
import pandas as pd

# Load Dataset
df = pd.read_csv("Loan prediction.csv")

# Display first 10 records
print("========== FIRST 10 RECORDS ==========")
print(df.head(10))

# Display all columns
print("\n========== FEATURES ==========")
print(df.columns)

# Identify Target Variable
print("\nTarget Variable : Loan_Status")

# Display Shape
print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\nNumber of Records :", df.shape[0])
print("Number of Attributes :", df.shape[1])
# Missing Values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Statistical Summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())


#2 answers
rom sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# Remove Loan_ID (not useful for prediction)
# ------------------------------------------------------------

df = df.drop("Loan_ID", axis=1)

# ------------------------------------------------------------
# Missing Values Before Preprocessing
# ------------------------------------------------------------

print("Missing Values Before Preprocessing")
print(df.isnull().sum())

# ------------------------------------------------------------
# Fill Missing Values
# ------------------------------------------------------------

# Categorical Columns
categorical_cols = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed"
]

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Numerical Columns
numerical_cols = [
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())
# ------------------------------------------------------------
# Check Missing Values Again
# ------------------------------------------------------------

print("\nMissing Values After Preprocessing")
print(df.isnull().sum())

# ------------------------------------------------------------
# Encode Categorical Columns
# ------------------------------------------------------------

le = LabelEncoder()

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

print("\nEncoded Dataset")
print(df.head())

# ------------------------------------------------------------
# Create Feature Matrix and Target Variable
# ------------------------------------------------------------

X = df.drop("Loan_Status", axis=1)

y = df["Loan_Status"]

print("\nFeature Matrix Shape :", X.shape)
print("Target Variable Shape :", y.shape)

# ------------------------------------------------------------
# Check Data Types
# ------------------------------------------------------------

print("\nData Types")
print(X.dtypes)

# ------------------------------------------------------------
# Standardize Features
# ------------------------------------------------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

print("\nFeature Scaling Completed Successfully.")

# ============================================================
# QUESTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================



import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the original dataset again
# (This keeps the text values for better graphs)

eda_df = pd.read_csv("Loan prediction.csv")

# Fill missing values for visualization

categorical_cols = ["Gender","Married","Dependents",
                    "Self_Employed"]

for col in categorical_cols:
    eda_df[col] = eda_df[col].fillna(eda_df[col].mode()[0])

numerical_cols = ["LoanAmount",
                  "Loan_Amount_Term",
                  "Credit_History"]

for col in numerical_cols:
    eda_df[col] = eda_df[col].fillna(eda_df[col].median())

# ============================================================
# Graph 1 : Loan Approval Distribution
# ============================================================

plt.figure(figsize=(6,4))

sns.countplot(x="Loan_Status", data=eda_df)

plt.title("Loan Approval Distribution")

plt.xlabel("Loan Status")

plt.ylabel("Number of Applicants")

plt.show()


# ============================================================
# Graph 2 : Applicant Income vs Loan Approval
# ============================================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x="Loan_Status",
    y="ApplicantIncome",
    data=eda_df
)

plt.title("Applicant Income vs Loan Approval")

plt.show()


# ============================================================
# Graph 3 : Credit History vs Loan Approval
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Credit_History",
    hue="Loan_Status",
    data=eda_df
)

plt.title("Credit History vs Loan Approval")

plt.show()


# ============================================================
# Graph 4 : Education vs Loan Approval
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Education",
    hue="Loan_Status",
    data=eda_df
)

plt.title("Education Level vs Loan Approval")

plt.show()


# ============================================================
# Graph 5 : Property Area vs Loan Approval
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Property_Area",
    hue="Loan_Status",
    data=eda_df
)

plt.title("Property Area vs Loan Approval")

plt.show()



# ============================================================
# FINAL THEORY ANSWERS
# ============================================================

# Question 1:
# Which feature appears most influential in loan approval?
#
# Answer:
# Credit_History appears to be the most influential feature.
# Applicants with a good credit history have a much higher
# chance of getting their loan approved.

# ------------------------------------------------------------

# Question 2:
# What patterns can be observed from the visualizations?
#
# Answer:
#
# 1. The number of approved loans is greater than rejected
#    loans.
#
# 2. Applicants with a good credit history are approved
#    more frequently.
#
# 3. Graduates have a slightly higher loan approval rate.
#
# 4. Applicants with higher income generally have better
#    chances of loan approval.
#
# 5. Semiurban and Urban property areas show higher loan
#    approval rates compared to Rural areas.

# ============================================================
# QUESTION 4 : TRAIN MACHINE LEARNING MODELS
# ============================================================


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

# ============================================================
# Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("Training Data Shape :", X_train.shape)
print("Testing Data Shape :", X_test.shape)

# ============================================================
# Logistic Regression
# ============================================================

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

acc_lr = accuracy_score(y_test, pred_lr)
pre_lr = precision_score(y_test, pred_lr)
rec_lr = recall_score(y_test, pred_lr)
f1_lr = f1_score(y_test, pred_lr)

print("\n========== Logistic Regression ==========")

print("Accuracy :", acc_lr)
print("Precision :", pre_lr)
print("Recall :", rec_lr)
print("F1 Score :", f1_lr)

# ============================================================
# Decision Tree Classifier
# ============================================================

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

pred_dt = dt.predict(X_test)

acc_dt = accuracy_score(y_test, pred_dt)
pre_dt = precision_score(y_test, pred_dt)
rec_dt = recall_score(y_test, pred_dt)
f1_dt = f1_score(y_test, pred_dt)

print("\n========== Decision Tree ==========")

print("Accuracy :", acc_dt)
print("Precision :", pre_dt)
print("Recall :", rec_dt)
print("F1 Score :", f1_dt)

# ============================================================
# Random Forest Classifier
# ============================================================

rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

acc_rf = accuracy_score(y_test, pred_rf)
pre_rf = precision_score(y_test, pred_rf)
rec_rf = recall_score(y_test, pred_rf)
f1_rf = f1_score(y_test, pred_rf)

print("\n========== Random Forest ==========")

print("Accuracy :", acc_rf)
print("Precision :", pre_rf)
print("Recall :", rec_rf)
print("F1 Score :", f1_rf)

# ============================================================
# Comparison Table
# ============================================================

comparison = pd.DataFrame({

    "Model":[

        "Logistic Regression",

        "Decision Tree",

        "Random Forest"

    ],

    "Accuracy":[

        acc_lr,

        acc_dt,

        acc_rf

    ],

    "Precision":[

        pre_lr,

        pre_dt,

        pre_rf

    ],

    "Recall":[

        rec_lr,

        rec_dt,

        rec_rf

    ],

    "F1 Score":[

        f1_lr,

        f1_dt,

        f1_rf

    ]

})

print("\n========== MODEL COMPARISON ==========")

print(comparison)

#5
# ============================================================
# QUESTION 5 : MODEL COMPARISON
# ============================================================



best_accuracy = comparison["Accuracy"].max()

best_model = comparison.loc[
    comparison["Accuracy"].idxmax(),
    "Model"
]

print("Best Model :", best_model)

print("Highest Accuracy :", best_accuracy)

# ============================================================
# THEORY ANSWERS
# ============================================================

# Question 1
# Identify the best performing model.

# Answer:
#
# The model having the highest Accuracy is selected as
# the best performing model.
#
# According to the output printed above,
# the best model is:
#
# print(best_model)

# ------------------------------------------------------------

# Question 2
# Justify your choice using evaluation metrics.

# Answer:
#
# The selected model has the highest Accuracy,
# Precision, Recall and F1 Score among the three
# models.
#
# Higher Accuracy indicates better prediction.
#
# Higher Precision means fewer false positives.
#
# Higher Recall means fewer false negatives.
#
# Higher F1 Score indicates a good balance
# between Precision and Recall.

# ------------------------------------------------------------

# Question 3
# Strengths and Limitations

# Logistic Regression
#
# Strengths:
# • Simple and easy to understand.
# • Fast training.
# • Works well for linear relationships.
#
# Limitations:
# • Cannot capture complex non-linear patterns.

# ------------------------------------------------------------

# Decision Tree
#
# Strengths:
# • Easy to visualize.
# • Handles both numerical and categorical data.
# • Captures non-linear relationships.
#
# Limitations:
# • Can overfit if the tree becomes too deep.

# ------------------------------------------------------------

# Random Forest
#
# Strengths:
# • Higher accuracy than a single Decision Tree.
# • Reduces overfitting.
# • Handles large datasets efficiently.
#
# Limitations:
# • Slower to train.
# • More memory is required.

# ============================================================
# Conclusion
#
# The model with the highest Accuracy from the comparison
# table should be selected as the final prediction model.
# ============================================================

# ============================================================
# QUESTION 6 : STRATIFIED 5-FOLD CROSS VALIDATION
# ============================================================


from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

# ============================================================
# Create Stratified K-Fold
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ============================================================
# Logistic Regression
# ============================================================

lr_scores = cross_val_score(
    lr,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\n========== Logistic Regression ==========")

print("Fold Accuracy :", lr_scores)

print("Mean Accuracy :", lr_scores.mean())

print("Standard Deviation :", lr_scores.std())

# ============================================================
# Decision Tree
# ============================================================

dt_scores = cross_val_score(
    dt,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\n========== Decision Tree ==========")

print("Fold Accuracy :", dt_scores)

print("Mean Accuracy :", dt_scores.mean())

print("Standard Deviation :", dt_scores.std())

# ============================================================
# Random Forest
# ============================================================

rf_scores = cross_val_score(
    rf,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\n========== Random Forest ==========")

print("Fold Accuracy :", rf_scores)

print("Mean Accuracy :", rf_scores.mean())

print("Standard Deviation :", rf_scores.std())

# ============================================================
# Comparison Table
# ============================================================

cv_table = pd.DataFrame({

    "Model":[

        "Logistic Regression",

        "Decision Tree",

        "Random Forest"

    ],

    "Mean Accuracy":[

        lr_scores.mean(),

        dt_scores.mean(),

        rf_scores.mean()

    ],

    "Standard Deviation":[

        lr_scores.std(),

        dt_scores.std(),

        rf_scores.std()

    ]

})

print("\n========== CROSS VALIDATION RESULTS ==========")

print(cv_table)

# ============================================================
# THEORY ANSWERS
# ============================================================

# Question 1
# Why is Stratified K-Fold preferred?

# Answer:
#
# Stratified K-Fold keeps the proportion of
# approved and rejected loans the same
# in every fold.
#
# This produces a fair and reliable evaluation.

# ------------------------------------------------------------

# Question 2
# Compare Cross Validation with Train-Test Split

# Answer:
#
# Train-Test Split evaluates the model only once.
#
# Cross Validation evaluates the model multiple times
# using different subsets.
#
# Therefore Cross Validation provides
# a more reliable estimate.

# ------------------------------------------------------------

# Question 3
# Which model is the most consistent?

best_cv = cv_table.loc[
    cv_table["Mean Accuracy"].idxmax(),
    "Model"
]

print("\nMost Consistent Model :", best_cv)

# Answer:
#
# The model having the highest Mean Accuracy
# and lowest Standard Deviation is considered
# the most consistent model.

# ============================================================
# QUESTION 7 : HYPERPARAMETER TUNING
# ============================================================

from sklearn.model_selection import GridSearchCV

# ============================================================
# Parameter Grid
# ============================================================

param_grid = {

    "n_estimators":[50,100,200],

    "max_depth":[3,5,10],

    "min_samples_split":[2,5,10]

}

# ============================================================
# Grid Search
# ============================================================

grid = GridSearchCV(

    estimator=RandomForestClassifier(random_state=42),

    param_grid=param_grid,

    cv=5,

    scoring="accuracy"

)

grid.fit(X_train,y_train)

# ============================================================
# Best Parameters
# ============================================================

print("\n========== BEST PARAMETERS ==========")

print(grid.best_params_)

# ============================================================
# Best Cross Validation Score
# ============================================================

print("\nBest Cross Validation Score")

print(grid.best_score_)

# ============================================================
# Best Model
# ============================================================

best_rf = grid.best_estimator_

# ============================================================
# Evaluate on Test Set
# ============================================================

pred_best = best_rf.predict(X_test)

acc = accuracy_score(y_test,pred_best)

pre = precision_score(y_test,pred_best)

rec = recall_score(y_test,pred_best)

f1 = f1_score(y_test,pred_best)

print("\n========== TUNED RANDOM FOREST ==========")

print("Accuracy :",acc)

print("Precision :",pre)

print("Recall :",rec)

print("F1 Score :",f1)

# ============================================================
# Before vs After Tuning
# ============================================================

comparison_tuning = pd.DataFrame({

    "Model":[

        "Random Forest Before Tuning",

        "Random Forest After Tuning"

    ],

    "Accuracy":[

        acc_rf,

        acc

    ],

    "Precision":[

        pre_rf,

        pre

    ],

    "Recall":[

        rec_rf,

        rec

    ],

    "F1 Score":[

        f1_rf,

        f1

    ]

})

print("\n========== BEFORE VS AFTER TUNING ==========")

print(comparison_tuning)

# ============================================================
# THEORY ANSWERS
# ============================================================

# Question 1
# Best Parameter Combination

# Answer:
#
# The best parameter combination is printed using:
#
# grid.best_params_

# ------------------------------------------------------------

# Question 2
# Best Cross Validation Score

# Answer:
#
# The best score is printed using:
#
# grid.best_score_

# ------------------------------------------------------------

# Question 3
# Evaluate Tuned Model

# Answer:
#
# The tuned Random Forest model is evaluated
# using Accuracy, Precision,
# Recall and F1 Score.

# ------------------------------------------------------------

# Comparison

# Before Tuning:
# Uses default Random Forest parameters.

# After Tuning:
# Uses optimized parameters selected
# by GridSearchCV.

# Usually the tuned model performs better
# than the default model.

# ============================================================
# QUESTION 8 : BIAS-VARIANCE TRADEOFF USING DECISION TREE
# ============================================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd

# ============================================================
# Create Empty Lists
# ============================================================

depths = [2, 5, 15]

train_accuracy = []

test_accuracy = []

# ============================================================
# Train Models
# ============================================================

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)

    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)

    test_acc = accuracy_score(y_test, test_pred)

    train_accuracy.append(train_acc)

    test_accuracy.append(test_acc)

    print("\n==============================")
    print("Decision Tree (max_depth =", depth, ")")
    print("==============================")

    print("Training Accuracy :", train_acc)

    print("Testing Accuracy :", test_acc)

# ============================================================
# Comparison Table
# ============================================================

comparison_depth = pd.DataFrame({

    "Max Depth": depths,

    "Training Accuracy": train_accuracy,

    "Testing Accuracy": test_accuracy

})

print("\n========== COMPARISON TABLE ==========")

print(comparison_depth)

# ============================================================
# Identify Underfitting
# ============================================================

underfit_depth = comparison_depth.loc[
    comparison_depth["Training Accuracy"].idxmin(),
    "Max Depth"
]

print("\nUnderfitting Model : max_depth =", underfit_depth)

# ============================================================
# Identify Overfitting
# ============================================================

gap = comparison_depth["Training Accuracy"] - comparison_depth["Testing Accuracy"]

overfit_depth = comparison_depth.loc[
    gap.idxmax(),
    "Max Depth"
]

print("Overfitting Model : max_depth =", overfit_depth)

# ============================================================
# Best Bias-Variance Balance
# ============================================================

best_depth = comparison_depth.loc[
    comparison_depth["Testing Accuracy"].idxmax(),
    "Max Depth"
]

print("Best Bias-Variance Balance : max_depth =", best_depth)

# ============================================================
# THEORY ANSWERS
# ============================================================

# Question 1
# Which model exhibits underfitting?
#
# Answer:
#
# The model with max_depth = 2 usually shows underfitting.
#
# Reason:
# The tree is very small and cannot learn enough
# patterns from the training data.
#
# Therefore both Training Accuracy and Testing Accuracy
# are comparatively lower.

# ------------------------------------------------------------

# Question 2
# Which model exhibits overfitting?
#
# Answer:
#
# The model with max_depth = 15 usually shows overfitting.
#
# Reason:
# It learns the training data almost perfectly,
# resulting in very high Training Accuracy but
# lower Testing Accuracy.
#
# This means the model memorizes the training data
# instead of learning general patterns.

# ------------------------------------------------------------

# Question 3
# Which model provides the best Bias-Variance Balance?
#
# Answer:
#
# The model having the highest Testing Accuracy
# with a small difference between Training Accuracy
# and Testing Accuracy provides the best balance.
#
# In most cases, max_depth = 5 provides the best
# Bias-Variance Tradeoff.

# ------------------------------------------------------------

# FINAL CONCLUSION
#
# • max_depth = 2  → Underfitting
#
# • max_depth = 15 → Overfitting
#
# • max_depth = 5  → Best Bias-Variance Balance
#
# Therefore, Decision Tree with max_depth = 5
# is the most suitable model among the three.
