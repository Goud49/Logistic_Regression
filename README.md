# Customer Churn Prediction

This project demonstrates a customer churn prediction workflow using logistic regression in Python. The notebook `Customer_Churn_Prediction.ipynb` includes data loading, preprocessing, training, evaluation, and model serialization.

## Files
- `Customer_Churn_Prediction.ipynb` - Jupyter notebook with the full churn prediction workflow.
- `model.pkl` - Serialized trained logistic regression model.
- `scaler.pkl` - Serialized `StandardScaler` used to scale numerical features.

## Requirements
Install the required Python packages before running the notebook:

```bash
pip install -r requirements.txt
```

## Dataset
The notebook expects a file named `WA_Fn-UseC_-Telco-Customer-Churn.csv` to be present in the same directory.

## Usage
1. Open `Customer_Churn_Prediction.ipynb`.
2. Run notebook cells sequentially.
3. The notebook will train a logistic regression model and save `model.pkl` and `scaler.pkl`.

## Notes
- Warnings are suppressed in the notebook for cleaner output.
- The model uses `StandardScaler` to normalize numerical features and `LabelEncoder` for categorical encoding.
