# ------------------------------------------------------------
# Project: Urban Air Quality and Health Risk Prediction
# Course: D682 - AI Optimization for Computer Scientists
# Algorithm: Random Forest Regression
# Framework: scikit-learn
#
# This program uses the DQN1 Dataset to predict healthRiskScore.
# The dataset includes weather, pollution, and environmental features
# such as pm2.5, no2, co2, humidity, temperature, wind speed, UV index,
# severityScore, and heatIndex.
#
# The goal is to train an AI model that can predict health risk based
# on air quality and weather-related conditions.
# ------------------------------------------------------------


# ------------------------------------------------------------
# Import required libraries
# ------------------------------------------------------------

# pandas is used to load and prepare the Excel dataset
import pandas as pd

# numpy is used for numerical calculations, including RMSE
import numpy as np

# train_test_split is used to split the dataset into training and testing data
from sklearn.model_selection import train_test_split

# RandomForestRegressor is the selected AI algorithm for this project
from sklearn.ensemble import RandomForestRegressor

# These metrics are used to evaluate how well the model performs
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------------------------
# Step 1: Load the dataset
# ------------------------------------------------------------
# The dataset file must be in the same project folder as this Python file.
# The Excel file is named "DQN1 Dataset.xlsx".
# The main worksheet containing the data is named "Data".

file_path = "DQN1 Dataset.xlsx"

df = pd.read_excel(file_path, sheet_name="Data")


# ------------------------------------------------------------
# Step 2: Preview the dataset
# ------------------------------------------------------------
# These print statements confirm that the file loaded correctly.
# They also help show the structure of the dataset before modeling.

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)

print("\nColumn names in the dataset:")
print(df.columns.tolist())

print("\nFirst five rows of the dataset:")
print(df.head())

print("\nMissing values in each column:")
print(df.isnull().sum())


# ------------------------------------------------------------
# Step 3: Clean the dataset
# ------------------------------------------------------------
# This dataset is expected to contain mostly numeric values.
# If there are any missing rows, they are removed so the model can train correctly.

df = df.dropna()


# ------------------------------------------------------------
# Step 4: Define the target variable
# ------------------------------------------------------------
# The target variable is the value the model is trying to predict.
# In this project, the target is healthRiskScore.

target = "healthRiskScore"


# ------------------------------------------------------------
# Step 5: Select features from the dataset
# ------------------------------------------------------------
# These are the input variables used to predict healthRiskScore.
# The selected features come directly from the DQN1 Dataset.
#
# healthRiskScore is not included here because it is the target value
# the model is supposed to predict.

feature_columns = [
    "datetimeEpoch",
    "tempmax",
    "tempmin",
    "temp",
    "feelslikemax",
    "feelslikemin",
    "feelslike",
    "pm2.5",
    "no2",
    "co2",
    "dew",
    "humidity",
    "precip",
    "precipprob",
    "precipcover",
    "windgust",
    "windspeed",
    "winddir",
    "pressure",
    "cloudcover",
    "visibility",
    "solarradiation",
    "solarenergy",
    "uvindex",
    "severerisk",
    "sunriseEpoch",
    "sunsetEpoch",
    "moonphase",
    "tempRange",
    "heatIndex",
    "severityScore",
    "month",
    "dayOfWeek",
    "isWeekend"
]


# ------------------------------------------------------------
# Step 6: Separate the features and target
# ------------------------------------------------------------
# X contains the input features.
# y contains the actual healthRiskScore values.

X = df[feature_columns]
y = df[target]


# ------------------------------------------------------------
# Step 7: Convert Boolean values into numbers
# ------------------------------------------------------------
# The isWeekend column is stored as True or False.
# Machine learning models work better when this is converted into 1 or 0.
#
# True becomes 1.
# False becomes 0.

X = X.copy()
X["isWeekend"] = X["isWeekend"].astype(int)


# ------------------------------------------------------------
# Step 8: Split the data into training and testing sets
# ------------------------------------------------------------
# The training set is used to teach the model.
# The testing set is used to evaluate how well the model performs on new data.
#
# test_size=0.20 means 20% of the data is used for testing.
# random_state=42 makes the results repeatable.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ------------------------------------------------------------
# Step 9: Create the Random Forest Regression model
# ------------------------------------------------------------
# n_estimators=100 means the model will create 100 decision trees.
# random_state=42 keeps the results consistent each time the program runs.

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# ------------------------------------------------------------
# Step 10: Train the model
# ------------------------------------------------------------
# The fit method trains the model by finding patterns between the
# selected input features and the healthRiskScore target.

model.fit(X_train, y_train)


# ------------------------------------------------------------
# Step 11: Make predictions
# ------------------------------------------------------------
# After training, the model predicts healthRiskScore values for the test data.

y_pred = model.predict(X_test)


# ------------------------------------------------------------
# Step 12: Evaluate the model
# ------------------------------------------------------------
# Mean Absolute Error measures the average size of prediction errors.
# Root Mean Squared Error gives more weight to larger prediction errors.
# R-squared shows how well the model explains the variation in healthRiskScore.

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\nModel Evaluation Results")
print("------------------------")
print("Mean Absolute Error:", round(mae, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R-squared Score:", round(r2, 4))


# ------------------------------------------------------------
# Step 13: Show feature importance
# ------------------------------------------------------------
# Feature importance shows which variables had the biggest impact
# on the model's predictions.

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop 10 Most Important Features")
print("-----------------------------")
print(feature_importance.head(10))


# ------------------------------------------------------------
# Step 14: Show sample prediction results
# ------------------------------------------------------------
# This table compares the actual healthRiskScore values with the
# predicted healthRiskScore values from the model.

results = pd.DataFrame({
    "Actual healthRiskScore": y_test.values,
    "Predicted healthRiskScore": y_pred
})

print("\nSample Prediction Results")
print("-------------------------")
print(results.head(10))


# ------------------------------------------------------------
# Step 15: Save prediction results to a CSV file
# ------------------------------------------------------------
# This creates a CSV file with the actual and predicted values.
# The file can be used as evidence of the model's output.

results.to_csv("prediction_results.csv", index=False)

print("\nPrediction results saved to prediction_results.csv")