# Insurance Charges Prediction

## Project Description

This project uses Machine Learning to predict medical insurance charges based on patient information such as age, sex, BMI, number of children, smoking status, and region.

## Dataset

The dataset contains demographic and health-related information used to estimate insurance costs.

## Technologies

* Python
* Pandas
* Scikit-learn
* XGBoost
* Matplotlib
* NumPy

## Project Structure

* preprocess.py → data cleaning and preprocessing
* pipeline.py → preprocessing pipeline
* train.py → model training
* evaluate.py → model evaluation
* tuning.py → hyperparameter optimization
* comparison.py → model comparison
* predict.py → prediction interface

## Models Used

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor
* Support Vector Regressor (SVR)

## Evaluation Metrics

* MAE
* RMSE
* R²

## How to Run

Install dependencies:

pip install -r requirements.txt

Run training:

python3 src/train.py

Run comparison:

python3 src/comparison.py

Run prediction:

python3 src/predict.py
