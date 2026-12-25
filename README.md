# Credit Default Risk

Predicts whether a credit card customer will default next month, explains why, and suggests whether to approve or decline further lending.

## Demo

### Approved customer

![App showing an approved customer](screenshots/approve.png)

### Declined customer

![App showing a declined customer](screenshots/decline.png)

## Where it's useful

Lenders need to spot risky customers before they miss a payment. A model like this can help to:

- flag existing card holders who may default next month
- support decisions on whether to keep extending credit
- show a credit officer the reasons behind each score
- choose a cutoff based on money earned and lost, not just accuracy

This is a learning project, not a system for real lending decisions.

## What the model does

1. **Input:** a customer's credit limit, repayment status, bill amounts and payment amounts over six months, plus age, education and marital status.
2. **Feature engineering:** adds four features:
   - `max_delay`: longest payment delay
   - `months_late`: number of months with a late payment
   - `utilisation`: latest bill divided by credit limit
   - `pay_ratio`: latest payment compared with the previous bill (capped between 0 and 1)
3. **Prediction:** a gradient boosting model (scikit-learn `HistGradientBoostingClassifier`) estimates the probability of default.
4. **Decision:** if the risk is below the cutoff (17% in the app), approve; otherwise decline.

`SEX` is left out of the model to avoid gender-based credit decisions.

## What is SHAP?

SHAP (SHapley Additive exPlanations) shows how much each feature pushed a prediction up or down.

In the app's waterfall chart:

- **Red bars** raise the risk of default.
- **Blue bars** lower it.
- **Longer bars** mean a bigger effect.

The chart starts at the model's average output, `E[f(X)]`, and ends at this customer's output, `f(x)`. These values are in log-odds, not percentages.

Across customers, recent payment delays (`max_delay`, `PAY_0`) matter most. High utilisation and a low credit limit also raise risk.

## Data

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Taiwan, 2005): 30,000 customers, about 22% of whom defaulted. The data is split 80% for training and 20% for testing.

## Results

**Cross-validation on training data (5-fold)**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (baseline) | 0.73 | 0.51 |
| Gradient boosting with added features | 0.79 | 0.56 |

**Test set:** ROC-AUC 0.78, PR-AUC 0.56.

**Calibration:** predicted probabilities are close to the actual default rates, so a 30% score means roughly a 30% chance of default.

**Cost-based cutoff:** assuming +1 unit per good customer and -5 per default, on 6,000 test customers:

| Strategy | Profit (units) |
|---|---|
| Approve everyone | -1,962 |
| Use the model's cutoff (approves 52%) | 1,339 |

## Features

- Calibration check
- Cost-based decision cutoff
- SHAP explanations
- Streamlit app to test different inputs

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- The data is old and from one market, so results may not apply elsewhere.
- The profit and loss values are assumed.
- Age, education and marital status are still used and would need a fairness review.
- Changing one input in the app does not update the rest of the customer's history.