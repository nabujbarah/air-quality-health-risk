# air-quality-health-risk

I built this project for AI Optimization for Computer Scientists (D682) at Western Governors University. I used Python and scikit-learn to predict a numerical health risk score from air quality, weather, and other environmental data.

## What I did

- Trained a baseline Random Forest regression model to predict health risk scores.
- Used feature selection and tuned the model with GridSearchCV and cross-validation.
- Compared the baseline and tuned models using mean absolute error (MAE), root mean squared error (RMSE), and R².
- Reviewed feature importance to see which inputs the model relied on most.

## Project files

- [Model code](air_quality_model.py) contains the Python script for training and evaluating the model.
- [Input dataset](DQN1%20Dataset.xlsx) contains the data used in the analysis.
- [Prediction results](prediction_results.csv) contains the model's saved predictions.
