import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from quapy.method.confidence import PushdownACC, PushdownPACC


def _binary_data(seed=0):
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_informative=6,
        n_redundant=1,
        random_state=seed,
    )
    return X, y


def _is_valid_prev(prev):
    prev = np.asarray(prev, dtype=float)
    return (
        prev.shape == (2,)
        and np.isfinite(prev).all()
        and np.all(prev >= 0)
        and np.all(prev <= 1)
        and abs(prev.sum() - 1.0) < 1e-8
    )


def test_pushdown_acc_fit_quantify_valid_vector():
    X, y = _binary_data(seed=1)
    q = PushdownACC(
        classifier=LogisticRegression(max_iter=500),
        val_split=0.25,
        summary="mean",
        support_strategy="clip",
        num_posterior_samples=4000,
        posterior_seed=7,
    )
    q.fit(X, y)
    prev = q.quantify(X[:80])
    assert _is_valid_prev(prev)


def test_pushdown_pacc_fit_quantify_valid_vector():
    X, y = _binary_data(seed=11)
    q = PushdownPACC(
        classifier=LogisticRegression(max_iter=500),
        val_split=0.25,
        summary="mean",
        support_strategy="clip",
        num_posterior_samples=4000,
        posterior_seed=7,
    )
    q.fit(X, y)
    prev = q.quantify(X[:80])
    assert _is_valid_prev(prev)


def test_pushdown_methods_handle_near_zero_denominator():
    X, y = _binary_data(seed=3)
    # Constant classifier tends to induce unstable/degenerate TPR-FPR denominator.
    const_cls = DummyClassifier(strategy="most_frequent")

    q_point = PushdownACC(
        classifier=const_cls,
        val_split=0.3,
        summary="mean",
        support_strategy="regularize_denominator",
        num_posterior_samples=2000,
    )
    q_point.fit(X, y)
    prev_point = q_point.quantify(X[:40])
    assert _is_valid_prev(prev_point)


def test_regularize_denominator_handles_zero_without_changing_small_sign():
    q = PushdownACC(
        support_strategy="regularize_denominator",
        denominator_epsilon=0.5,
    )

    q_samples, valid = q._transform_q(0.3, np.asarray([0.5]), np.asarray([0.5]))
    assert valid[0]
    assert q_samples[0] == 0.4

    q_samples, valid = q._transform_q(0.3, np.asarray([0.51]), np.asarray([0.5]))
    assert valid[0]
    assert q_samples[0] == 0.0


def test_transfer_epsilon_zero_preserves_pushdown_acc_samples():
    X, y = _binary_data(seed=13)
    val_split = (X[:80], y[:80])
    kwargs = {
        "val_split": val_split,
        "summary": "mean",
        "support_strategy": "reject_small_denominator",
        "num_posterior_samples": 1000,
        "posterior_seed": 19,
        "sampling_backend": "numpy",
    }
    baseline = PushdownACC(classifier=LogisticRegression(max_iter=500), **kwargs).fit(X[80:], y[80:])
    transferred = PushdownACC(
        classifier=LogisticRegression(max_iter=500), **kwargs, transfer_epsilon=0.0, transfer_distance="fisher"
    ).fit(X[80:], y[80:])

    baseline_samples = baseline.sample_from_posterior(baseline.classify(X[:50]))
    transferred_samples = transferred.sample_from_posterior(transferred.classify(X[:50]))

    assert np.array_equal(baseline_samples, transferred_samples)
    assert transferred.transfer_acceptance_rate_ == 1.0


@pytest.mark.parametrize("transfer_distance", ["fisher", "euclidean"])
def test_pushdown_acc_transfer_returns_valid_prevalence(transfer_distance):
    X, y = _binary_data(seed=17)
    q = PushdownACC(
        classifier=LogisticRegression(max_iter=500),
        val_split=(X[:80], y[:80]),
        summary="mean",
        support_strategy="reject_small_denominator",
        num_posterior_samples=1500,
        posterior_seed=23,
        sampling_backend="numpy",
        transfer_epsilon=0.05,
        transfer_distance=transfer_distance,
    )
    q.fit(X[80:], y[80:])
    prev = q.quantify(X[:60])

    assert _is_valid_prev(prev)
    assert 0.0 < q.transfer_acceptance_rate_ <= 1.0


@pytest.mark.parametrize("transfer_distance", ["fisher", "euclidean"])
def test_pushdown_pacc_transfer_returns_valid_prevalence(transfer_distance):
    X, y = _binary_data(seed=29)
    q = PushdownPACC(
        classifier=LogisticRegression(max_iter=500),
        val_split=(X[:80], y[:80]),
        summary="mean",
        support_strategy="reject_small_denominator",
        num_posterior_samples=1500,
        posterior_seed=31,
        sampling_backend="numpy",
        transfer_epsilon=0.05,
        transfer_distance=transfer_distance,
    )
    q.fit(X[80:], y[80:])
    prev = q.quantify(X[:60])

    assert _is_valid_prev(prev)
    assert 0.0 < q.transfer_acceptance_rate_ <= 1.0


def test_transfer_parameter_validation():
    with pytest.raises(ValueError, match="transfer_epsilon"):
        PushdownACC(transfer_epsilon=-0.1)._check_init_parameters()

    with pytest.raises(ValueError, match="transfer_distance"):
        PushdownACC(transfer_distance="unknown")._check_init_parameters()
