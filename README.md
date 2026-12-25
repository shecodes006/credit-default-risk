# Credit Default Risk

Predicts whether a credit card customer will default next month.

**Data:** UCI Default of Credit Card Clients (Taiwan, 2005)

**Results (test set)**
- ROC-AUC 0.78, PR-AUC 0.56 (boosting with added features)
- Cost-based cutoff: profit of 1,339 units vs -1,962 approving everyone
  (assumes +1 per good customer, -5 per default)

**Features:** calibration check, SHAP explanations, Streamlit app

**Limitations:** old data from one market; profit values are assumed.

**Run:** `pip install -r requirements.txt`, then `streamlit run app.py`