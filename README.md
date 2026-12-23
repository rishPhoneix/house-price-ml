# California House Price Predictor

Compares tuned regression models (Ridge, Decision Tree, Random Forest, Gradient Boosting)
and serves the best one in a Streamlit app.

## Project files
- [Task 2 notebook](task2/AI_ML_Task2_Model_Comparison.ipynb)
- [Task 2 report (PDF)](task2/AI_ML_Task2_Report.pdf)
- [Task 2 results table](task2/model_comparison.csv)
- [Training script](train.py)
- [Web app](app.py)

## App model results
| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Gradient Boosting | 0.461 | 0.449 | 0.297 | 0.846 |
| Random Forest | 0.519 | 0.517 | 0.336 | 0.796 |
| Decision Tree | 0.619 | 0.604 | 0.410 | 0.722 |
| Ridge | 0.721 | 0.746 | 0.533 | 0.576 |

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Method
- 80/20 train-test split; hyperparameters tuned with 5-fold cross-validation on the training set
- The model is chosen by cross-validation RMSE; test metrics are for reporting
- The app shows an approximate range from out-of-fold errors

## Limitations
The data is from the 1990 US census and house values are capped near $500,000.