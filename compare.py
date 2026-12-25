"""Compare ways to detect rare fraud: python compare.py"""
from pathlib import Path
from time import perf_counter

import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import NearMiss, RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from data import load_transactions, prepare, split

ROOT = Path(__file__).resolve().parent


def logistic(sampler=None, **options):
    """The sampler only runs while training. The test data keeps its real balance."""
    steps = [StandardScaler(), sampler, LogisticRegression(max_iter=1000, **options)]
    return make_pipeline(*[step for step in steps if step is not None])


def balancing_methods():
    return {
        "No balancing": logistic(),
        "Class weights": logistic(class_weight="balanced"),
        "Random oversampling": logistic(RandomOverSampler(random_state=0)),
        "SMOTE": logistic(SMOTE(random_state=0)),
        "Random undersampling": logistic(RandomUnderSampler(random_state=0)),
        "NearMiss": logistic(NearMiss()),
    }


def models():
    return {
        "Logistic regression": logistic(),
        "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, class_weight="balanced",
                                                            random_state=0),
        "Random forest": RandomForestClassifier(300, n_jobs=-1, random_state=0),
    }


def evaluate(model, X_train, X_test, y_train, y_test):
    """Train on one part and score on the other. Return the scores and the fraud probabilities."""
    probability = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    predicted = probability >= 0.5
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted),
        "average_precision": average_precision_score(y_test, probability),
        "false_alarms": int((predicted & (y_test == 0)).sum()),
    }, probability


def run(candidates, *parts):
    rows, probabilities = {}, {}
    for name, model in candidates.items():
        start = perf_counter()
        rows[name], probabilities[name] = evaluate(model, *parts)
        print(f"  {name}: {perf_counter() - start:.0f} s", flush=True)
    return pd.DataFrame(rows).T.astype({"false_alarms": int}), probabilities


def plot(probabilities, y_test, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.6))
    for (name, probability), color in zip(probabilities.items(), ["#94a3b8", "#f97316", "#2563eb"]):
        precision, recall, _ = precision_recall_curve(y_test, probability)
        axis.plot(recall, precision, color=color, linewidth=2, label=name)
    axis.set(xlabel="Share of fraud caught (recall)", ylabel="Share of alarms that are fraud (precision)",
             xlim=(0, 1), ylim=(0, 1.03))
    axis.grid(alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    features, fraud, amounts = prepare(load_transactions())
    print(f"Transactions: {len(fraud):,}, fraud: {fraud.sum()} ({fraud.mean():.3%})")
    X_train, X_test, y_train, y_test, _, test_amounts = split(features, fraud, amounts, target=fraud)
    parts = (X_train, X_test, y_train, y_test)
    print(f"Test set: {len(y_test):,} transactions, {y_test.sum()} fraud. "
          f"Never raising an alarm would be {1 - y_test.mean():.2%} accurate.\n")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    for title, candidates in [("balancing", balancing_methods()), ("models", models())]:
        print(title.capitalize())
        table, probabilities = run(candidates, *parts)
        table.round(4).to_csv(results / f"{title}.csv", index_label="method")
        print(table.to_string(float_format="{:.4f}".format), "\n", flush=True)

    # The dashboard uses these scores, so it runs without the 150 MB dataset.
    best = table["average_precision"].idxmax()
    pd.DataFrame({
        "probability": probabilities[best].round(4), "fraud": y_test.to_numpy(), "amount": test_amounts.to_numpy(),
    }).to_csv(results / "test_scores.csv.gz", index=False)
    print(f"Best model: {best}")
    (ROOT / "docs").mkdir(exist_ok=True)
    plot(probabilities, y_test, ROOT / "docs" / "precision_recall.png")


if __name__ == "__main__":
    main()
