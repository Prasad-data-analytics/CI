
# CO2 Intelligence Platform

An enterprise-oriented manufacturing CO2 emissions platform with data cleaning, machine learning predictions, model evaluation and interactive analytics.

## 1. Features

- Dataset upload (CSV and Excel)
- Data quality assessment
- Data cleaning and preprocessing
- CO2 emissions prediction using Gradient Boosting
- Actual vs Predicted comparison
- Model evaluation (MAE, RMSE, R2, MAPE)
- Prediction error analysis
- Interactive Streamlit dashboard
- CSV export

## 2. Technology Stack

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Gradient Boosting
- Joblib
- Streamlit
- Matplotlib

## 3. Project Setup

Clone or copy the project to your computer.

Open the project folder in VS Code.

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

## 4. Run the Application

From the project root:

    python -m streamlit run src/app/streamlit_app.py

## 5. Important Files

- src/app/streamlit_app.py : Main application
- src/services/cleaning_service.py : Data cleaning
- src/services/prediction_service.py : ML predictions
- src/services/evaluation_service.py : Model evaluation
- models/ : Trained ML models
- data/ : Raw and processed datasets
- requirements.txt : Python dependencies

## 6. Important

Keep the models and data folders when transferring the project.

The virtual environment should be recreated on each computer.

Never commit passwords, API keys or secrets to Git.
