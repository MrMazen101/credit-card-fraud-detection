# Credit Card Fraud Detection

![tests](https://github.com/MrMazen101/credit-card-fraud-detection/actions/workflows/tests.yml/badge.svg)

Finds fraudulent card payments in 284,807 real transactions, where only about 1 in 600 is fraud.

![Moving the alarm threshold changes the fraud caught and the false alarms](docs/demo.gif)

## Results

Tested on 56,746 transactions the models did not train on, 95 of them fraud:

| Model | Fraud caught | Alarms that are fraud | False alarms | Average precision |
|---|---|---|---|---|
| Logistic regression | 59% | 85% | 10 | 0.700 |
| Gradient boosting | 83% | 34% | 153 | 0.721 |
| **Random forest** | **74%** | **97%** | **2** | **0.801** |

The random forest stops €10,714 of the €14,766 lost to fraud in the test set.

![Precision and recall of each model](docs/precision_recall.png)

**Accuracy is misleading here.** A system that never raises an alarm is 99.83% accurate and catches nothing, so
the models are compared on the fraud they catch and the false alarms they raise.

## Does balancing the data help?

Fraud is so rare that models tend to ignore it. This table trains the same logistic regression with six ways of
balancing the training data:

| Method | Fraud caught | Alarms that are fraud | False alarms |
|---|---|---|---|
| No balancing | 59% | 85% | 10 |
| Class weights | 87% | 6% | 1,422 |
| Random oversampling | 87% | 5% | 1,430 |
| SMOTE | 87% | 5% | 1,518 |
| Random undersampling | 88% | 3% | 2,557 |
| NearMiss | 92% | 0.4% | 22,158 |

Balancing catches more fraud, but it floods honest customers with alarms. Choosing a stronger model helped more.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard, uses the saved test results
python compare.py        # repeat the full comparison
```

`compare.py` downloads the dataset (150 MB) the first time.

## Tests

```bash
pip install pytest
pytest
```

The tests use a small generated dataset, so they do not need the download.

## Data

[Credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group of
the Université Libre de Bruxelles. The card details are anonymised as 28 numeric features.
