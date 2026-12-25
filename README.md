# Customer Churn & Retention

An interactive machine-learning application that predicts whether a telecom customer is likely to churn. The project includes a trained scikit-learn model, a Streamlit web interface, the source dataset, and a Jupyter notebook for data analysis and model training.

## Features

- Predict customer churn probability from demographic, account, and service attributes
- Display low-risk or high-risk churn status
- Compare customer tenure, contract, billing, and service details
- Explore model development and evaluation in the included notebook

## Project Files

- `app.py` - Streamlit prediction interface
- `Churn_model.pkl` - Trained churn prediction model
- `Telco-Customer-Churn.csv` - Telco customer dataset
- `customerchurn.ipynb` - Data preparation, feature engineering, training, and evaluation
- `requirements.txt` - Python dependencies

## Run Locally

1. Create and activate a virtual environment:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Start the application:

```powershell
streamlit run app.py
```

Open the local URL shown by Streamlit in your browser.

## Model Workflow

The notebook performs exploratory data analysis, converts and engineers customer features, splits the data into training and test sets, and compares machine-learning classifiers. The selected model and preprocessing pipeline are saved as `Churn_model.pkl` for use in the Streamlit app.
