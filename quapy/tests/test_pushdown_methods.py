import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from quapy.method.confidence import (
    DiscretePushdownACC,
    FiniteSamplePushdownACC,
    PushdownACC,
    PushdownPACC,
    _log_beta_binomial_convolution_pmf,
    _log_beta_binomial_pmf,
)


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


def _assert_multiple_interval_regions(regions, levels):
    assert isinstance(regions, list)
    assert len(regions) == len(levels)
    widths = []
    for region in regions:
        assert np.all(region.I_low <= region.I_high)
        widths.append(float(region.I_high[1] - region.I_low[1]))
    assert widths == sorted(widths)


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


@pytest.mark.parametrize("quantifier_cls", [PushdownACC, PushdownPACC])
def test_pushdown_methods_accept_multiple_confidence_levels(quantifier_cls):
    X, y = _binary_data(seed=23)
    levels = [0.8, 0.9]
    q = quantifier_cls(
        classifier=LogisticRegression(max_iter=500),
        val_split=0.25,
        summary="mean",
        support_strategy="clip",
        num_posterior_samples=1000,
        posterior_seed=7,
        sampling_backend="numpy",
        region="intervals",
    )
    q.fit(X, y)

    prev, regions = q.quantify_conf(X[:80], confidence_level=levels)

    assert _is_valid_prev(prev)
    _assert_multiple_interval_regions(regions, levels)


def test_discrete_pushdown_acc_accepts_numpy_confidence_levels():
    X, y = _binary_data(seed=31)
    levels = np.asarray([0.75, 0.9])
    q = DiscretePushdownACC(
        classifier=LogisticRegression(max_iter=500),
        val_split=0.25,
        summary="mean",
        support_strategy="clip",
        num_posterior_samples=1000,
        posterior_seed=11,
        sampling_backend="numpy",
        region="intervals",
    )
    q.fit(X, y)

    prev, regions = q.quantify_conf(X[:50], confidence_level=levels)

    assert _is_valid_prev(prev)
    _assert_multiple_interval_regions(regions, levels)


def test_beta_binomial_pmf_uniform_prior_is_uniform():
    n = 5
    log_pmf = _log_beta_binomial_pmf(np.arange(n + 1), n=n, alpha=1.0, beta=1.0)
    pmf = np.exp(log_pmf)

    assert np.allclose(pmf, np.ones(n + 1) / (n + 1))
    assert abs(pmf.sum() - 1.0) < 1e-12


def test_beta_binomial_convolution_reduces_to_single_class_edges():
    n = 7
    tpr_alpha, tpr_beta = 8.0, 3.0
    fpr_alpha, fpr_beta = 2.0, 9.0

    for k in range(n + 1):
        log_only_negative = _log_beta_binomial_convolution_pmf(
            predicted_positive_count=k,
            true_positive_count=0,
            sample_size=n,
            tpr_alpha=tpr_alpha,
            tpr_beta=tpr_beta,
            fpr_alpha=fpr_alpha,
            fpr_beta=fpr_beta,
        )
        log_fpr = float(_log_beta_binomial_pmf(k, n=n, alpha=fpr_alpha, beta=fpr_beta))
        assert np.isclose(log_only_negative, log_fpr)

        log_only_positive = _log_beta_binomial_convolution_pmf(
            predicted_positive_count=k,
            true_positive_count=n,
            sample_size=n,
            tpr_alpha=tpr_alpha,
            tpr_beta=tpr_beta,
            fpr_alpha=fpr_alpha,
            fpr_beta=fpr_beta,
        )
        log_tpr = float(_log_beta_binomial_pmf(k, n=n, alpha=tpr_alpha, beta=tpr_beta))
        assert np.isclose(log_only_positive, log_tpr)


def _finite_sample_quantifier_with_params(summary="mode", **params):
    classifier = DummyClassifier(strategy="most_frequent")
    q = FiniteSamplePushdownACC(
        classifier=classifier,
        summary=summary,
        region="intervals",
        num_posterior_samples=1000,
    )
    q.classifier.classes_ = np.asarray([0, 1])
    q._beta_params = params
    return q


def test_finite_sample_pushdown_acc_posterior_lives_on_count_grid():
    sample_size = 11
    q = _finite_sample_quantifier_with_params(
        tpr_alpha=15.0,
        tpr_beta=2.0,
        fpr_alpha=2.0,
        fpr_beta=15.0,
    )

    grid, posterior_mass = q._discrete_prevalence_posterior(np.asarray([1] * 6 + [0] * 5))

    assert grid.shape == (sample_size + 1,)
    assert posterior_mass.shape == (sample_size + 1,)
    assert np.allclose(grid * sample_size, np.arange(sample_size + 1))
    assert np.isfinite(posterior_mass).all()
    assert np.all(posterior_mass >= 0)
    assert abs(posterior_mass.sum() - 1.0) < 1e-12


def test_finite_sample_pushdown_acc_mean_summary_uses_posterior_expectation():
    q = _finite_sample_quantifier_with_params(summary="mean")
    grid = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
    posterior_mass = np.asarray([0.05, 0.30, 0.25, 0.25, 0.15])

    expected = float(np.sum(grid * posterior_mass))
    point = q._summarize_discrete_posterior(grid, posterior_mass)

    assert np.isclose(point, expected)
    assert not np.isclose(point * 4, np.rint(point * 4))


def test_finite_sample_pushdown_acc_rounded_mean_preserves_legacy_grid_rounding():
    q = _finite_sample_quantifier_with_params(summary="rounded_mean")
    grid = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
    posterior_mass = np.asarray([0.05, 0.30, 0.25, 0.25, 0.15])

    point = q._summarize_discrete_posterior(grid, posterior_mass)

    assert point == 0.5
    assert np.isclose(point * 4, np.rint(point * 4))


def test_finite_sample_pushdown_acc_extreme_counts_have_expected_modes():
    q = _finite_sample_quantifier_with_params(
        tpr_alpha=80.0,
        tpr_beta=1.0,
        fpr_alpha=1.0,
        fpr_beta=80.0,
    )
    sample_size = 20

    grid_zero, mass_zero = q._discrete_prevalence_posterior(np.zeros(sample_size, dtype=int))
    grid_one, mass_one = q._discrete_prevalence_posterior(np.ones(sample_size, dtype=int))

    assert grid_zero[int(np.argmax(mass_zero))] <= 1 / sample_size
    assert grid_one[int(np.argmax(mass_one))] >= (sample_size - 1) / sample_size


def test_finite_sample_pushdown_acc_rejects_transfer_radius():
    with pytest.raises(ValueError, match="transfer_epsilon"):
        FiniteSamplePushdownACC(transfer_epsilon=0.1)._check_init_parameters()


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
