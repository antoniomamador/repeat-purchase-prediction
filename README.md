# Everything & Then Some: Predicting Repeat Purchases with ML

Machine Learning 2026/2027, Group 36

**Authors:** António Amador, Tiago Sequeira, Miguel Cunha

## The problem

Everything & Then Some, a diversified wholesaler, wants to know at each purchase whether the customer will buy again within the next 90 days, so that commercial actions can target customers who are unlikely to return on their own.

We treat this as binary classification: one row per purchase, target `repeat_purchase_90d` (1 = the customer buys again within 90 days). The main metric is F1 on the repeat class. Always predicting a repeat already gives a high F1, so every score is read against that floor.

## Results

The final model is a neural network with three hidden layers of 64 logistic units and a decision threshold of 0.43.

| Evaluation | F1 | Floor (always 1) |
|---|---|---|
| Cross-validation, ten time-ordered folds | 0.754 | 0.711 |
| Nested check, five most recent folds | 0.734 | 0.700 |
| Holdout, 1,298 purchases from 2023-06-17 | 0.768 | 0.753 |
| Kaggle | 0.792 | - |

ROC-AUC is 0.787 in cross-validation and 0.785 on the holdout. All the tuned models are within the noise of each other; the network was kept as the simplest candidate tied with the best. The nested check, which repeats the main steps of the model selection inside each fold, is the more cautious estimate.

## Main findings

- **Recent activity carries almost all of the signal.** Purchase counts and spend over the last 30 to 365 days reach 96% of the full model's gain over the floor.
- **What is bought today says little** about whether the customer returns.
- **A small model is enough.** A logistic regression on seven recency and frequency features matches the same model on all the columns.
- **The model is not reliable** for first purchases or for customers inactive for more than 180 days.
- **Its probabilities are most useful for ranking.** Among the 10% of purchases with the highest probability, 99% are followed by a repeat; the lowest 20% contains about a third of all purchases without one.

## Notebook structure

Everything is in `Group36_MLproject.ipynb`:

| Part | Content |
|---|---|
| I. Identifying Business Needs | metric, floor, time-ordered validation with a 90-day gap |
| II. Data Exploration and Preprocessing | impossible values, missing data, long tails, cleaning recipe |
| III. Binary Classification & Optimization | encoding, feature selection, seven tuned model families, voting, stacking, nested check |
| IV. Open-Ended Section | what drives a repeat, how stable it is, where the model fails and how to use it |
| V. Deployment | holdout score, refit on all labelled purchases, submission file |

## Data

The data was provided for the course and is not included in this repository. To run the notebook, place these four files in the same folder as it:

- `train.csv`: 6,534 labelled purchases
- `test.csv`: 986 purchases to predict
- `clientes.csv`: customer table
- `sample_submission.csv`: submission format

## How to run

The results were obtained with Python 3.13.5 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
jupyter notebook Group36_MLproject.ipynb
```

Then choose **Run All**. The hyperparameter searches take about 3.5 hours in total, almost 2 of them for stacking. The last part writes `group36_submission.csv`.
