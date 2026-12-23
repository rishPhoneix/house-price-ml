<div align="center">

# 🏠 California House Price Predictor

**Estimate median house values in California with a tuned machine learning model**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://house-price-ml-mzvv9dappgmnrfuxttvapmm.streamlit.app/)

[![tests](https://github.com/rishPhoneix/house-price-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/rishPhoneix/house-price-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)

</div>

![App screenshot](screenshot.png)

---

## ✨ Features

- 🔮 Instant price estimate with a typical error range
- 📍 Five preset cities with a map
- 📈 "What if income changes?" chart
- 📊 Side-by-side model comparison
- ✅ Automated test with GitHub Actions

## 🏆 Results

**Gradient Boosting** was selected by 5-fold cross-validation.

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| **Gradient Boosting** | **0.461** | **0.449** | **0.297** | **0.846** |
| Random Forest | 0.519 | 0.517 | 0.336 | 0.796 |
| Decision Tree | 0.619 | 0.604 | 0.410 | 0.722 |
| Ridge | 0.721 | 0.746 | 0.533 | 0.576 |

RMSE and MAE are in units of $100,000, so the average error (MAE) is about **$29,700**.

## ⚙️ How it works

```mermaid
flowchart LR
    A[California Housing data] --> B[Train/test split 80/20]
    B --> C[Tune 4 models with 5-fold CV]
    C --> D[Select lowest CV RMSE]
    D --> E[Save model]
    E --> F[Streamlit app]
```

**Inputs:** median income, house age, average rooms, average bedrooms, population, people per household and location.

## 🚀 Run locally

```bash
git clone https://github.com/rishPhoneix/house-price-ml.git
cd house-price-ml
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py               # optional: a trained model is included
streamlit run app.py
```

## 📓 Analysis (Task 2)

The first stage compared Linear Regression, Ridge and a Decision Tree (max depth 9). The tree performed best, with test RMSE 0.644 and R² 0.683.

![Task 2 RMSE comparison](task2/rmse_comparison.png)

- [Notebook](task2/AI_ML_Task2_Model_Comparison.ipynb)
- [Report (PDF)](task2/AI_ML_Task2_Report.pdf)
- [Results table](task2/model_comparison.csv)

## 📁 Project structure

```
├── app.py              # Streamlit web app
├── train.py            # tuning and model selection
├── models/             # saved model and metrics
├── task2/              # notebook, report and charts
├── tests/              # automated test
└── .github/workflows/  # CI
```

## ✅ Test results

| Check | Result |
|---|---|
| GitHub Actions `tests`, run #1 (commit `eca1fd8`, 23 Dec 2026) | ✅ Passed in 47s |

[The test](tests/test_project.py) trains on small dummy data and checks that:

- a model is saved and can be loaded again
- the selected model has the lowest CV RMSE
- the lower error bound is below the upper bound
- predictions are valid numbers

It tests that the code works, not how accurate the real model is. See [all test runs](https://github.com/rishPhoneix/house-price-ml/actions).

## ⚠️ Limitations

- Data is from the 1990 US census, so these are **not current market prices**.
- House values are capped near $500,000, so expensive homes are under-predicted.

## 👩‍💻 Author

**Rishita Singh** · [@rishPhoneix](https://github.com/rishPhoneix)