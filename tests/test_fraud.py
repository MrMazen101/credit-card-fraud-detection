import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compare import balancing_methods, evaluate  # noqa: E402
from data import prepare, split  # noqa: E402


@pytest.fixture(scope="module")
def parts():
    """A small generated dataset with 3% fraud, so the tests do not need the download."""
    X, y = make_classification(4000, 8, n_informative=5, weights=[0.97], class_sep=1.5, flip_y=0, random_state=0)
    X, y = pd.DataFrame(X), pd.Series(y)
    return split(X, y, target=y)


def test_prepare_removes_repeats_and_replaces_the_amount():
    raw = pd.DataFrame({"Time": [0, 0, 5], "V1": [1.0, 1.0, 2.0], "Amount": [0.0, 0.0, 9.0], "Class": [0, 0, 1]})
    features, fraud, amounts = prepare(raw)
    assert list(features) == ["V1", "LogAmount"]
    assert features["LogAmount"].tolist() == [0.0, pytest.approx(np.log(10))]
    assert fraud.tolist() == [0, 1]
    assert amounts.tolist() == [0.0, 9.0]


def test_split_keeps_the_share_of_fraud(parts):
    _, _, y_train, y_test = parts
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.002)


@pytest.mark.parametrize("name", balancing_methods())
def test_each_method_trains_its_own_model(parts, name):
    scores, probability = evaluate(balancing_methods()[name], *parts)
    assert len(probability) == len(parts[1])
    assert scores["average_precision"] > 0.3


def test_balancing_catches_more_fraud_with_more_false_alarms(parts):
    plain = evaluate(balancing_methods()["No balancing"], *parts)[0]
    weighted = evaluate(balancing_methods()["Class weights"], *parts)[0]
    assert weighted["recall"] > plain["recall"]
    assert weighted["false_alarms"] > plain["false_alarms"]


def test_dashboard_trades_alarms_for_caught_fraud():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    alarms = {}
    for threshold in (0.1, 0.9):
        app.slider[0].set_value(threshold).run()
        assert not app.exception
        alarms[threshold] = int(app.metric[1].value.replace(",", ""))
    assert alarms[0.1] > alarms[0.9]
