import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from quapy.method.confidence import ConfidenceIntervals, MulticlassFiniteSamplePushdownACC
from quapy.method.multiclass import Exact, streamed, summary


@pytest.fixture
def data():
    x = np.repeat(np.eye(4), 12, axis=0)
    y = np.repeat(["a", "c", "g", "z"], 12)
    return x, y, x[[0, 1, 12, 24, 25]]


@pytest.mark.parametrize("backend", ["auto", "exact", "direct", "quadrature", "importance"])
def test_marginal_intervals(data, backend):
    x, y, target = data
    model = MulticlassFiniteSamplePushdownACC(LogisticRegression(), backend=backend, val_split=3, random_state=21)
    fitted = clone(model).fit(x, y)
    np.testing.assert_array_equal(fitted.calibration_, 12 * np.eye(4))
    point, region = fitted.quantify_conf(target, confidence_level=0.8)
    assert isinstance(region, ConfidenceIntervals)
    np.testing.assert_array_equal(point, region.point_estimate())
    np.testing.assert_array_equal(point, fitted.quantify(target))
    k = np.array([2, 1, 2, 0])
    if backend == "importance":
        h, _ = streamed(fitted.calibration_ + 0.5, k, model.n_samples, np.random.default_rng(21))
        expected = summary(h, confidence_level=0.8)
    else:
        expected = Exact(fitted.calibration_, 5).summary(k, confidence_level=0.8)
    np.testing.assert_allclose([point, region.I_low, region.I_high], expected, atol=1e-12)


def test_prefitted_and_large_target(data):
    x, y, target = data
    classifier = LogisticRegression().fit(x, y)
    model = MulticlassFiniteSamplePushdownACC(classifier, fit_classifier=False, val_split=None, n_samples=512)
    model.fit(x, y)
    large = np.tile(target, (100, 1))
    point = model.quantify(large)
    np.testing.assert_allclose(point.sum(), 1)
    model.set_params(backend="importance")
    np.testing.assert_array_equal(point, model.quantify(large))
    with pytest.raises(ValueError):
        model.aggregate(["unknown"])
    with pytest.raises(ValueError):
        model.aggregate([])
    with pytest.raises(ValueError):
        model.quantify_conf(target, confidence_level=1)
