from typing import Literal, overload
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import confusion_matrix

import quapy as qp
import quapy.functional as F
from quapy.method import _bayesian
from quapy.method.aggregative import AggregativeCrispQuantifier, AggregativeSoftQuantifier
from quapy.data import LabelledCollection
from quapy.method.aggregative import AggregativeQuantifier
from quapy.method.base import BinaryQuantifier
from scipy.stats import chi2
from sklearn.utils import resample
from abc import ABC, abstractmethod, ABCMeta
from scipy.special import softmax, factorial, gammaln, logsumexp
import copy
from functools import lru_cache

try:
    import jax.random as jrandom

    JAX_AVAILABLE = True
except Exception:
    jrandom = None  # ty:ignore[invalid-assignment]
    JAX_AVAILABLE = False

"""
This module provides implementation of different types of confidence regions, and the implementation of Bootstrap
for AggregativeQuantifiers.
"""


class ConfidenceRegionABC(ABC):
    """
    Abstract class of confidence regions
    """

    @abstractmethod
    def point_estimate(self) -> np.ndarray:
        """
        Returns the point estimate corresponding to a set of bootstrap estimates.

        :return: np.ndarray
        """
        ...

    def ndim(self) -> int:
        """
        Number of dimensions of the region. This number corresponds to the total number of classes. The dimensionality
        of the simplex is therefore ndim-1

        :return: int
        """
        return len(self.point_estimate())

    @abstractmethod
    def coverage(self, true_value) -> float:
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        ...

    @lru_cache
    def simplex_portion(self):
        """
        Computes the fraction of the simplex which is covered by the region. This is not the volume of the region
        itself (which could lie outside the boundaries of the simplex), but the actual fraction of the simplex
        contained in the region. A default implementation, based on Monte Carlo approximation, is provided.

        :return: float, the fraction of the simplex covered by the region
        """
        return self.montecarlo_proportion()

    @lru_cache
    def montecarlo_proportion(self, n_trials=10_000):
        """
        Estimates, via a Monte Carlo approach, the fraction of the simplex covered by the region. This is carried
        out by returning the fraction of the `n_trials` points, uniformly drawn at random from the simplex, that
        are included in the region. The value is only computed once when multiple calls are made.

        :return: float in [0,1]
        """
        with qp.util.temp_seed(0):
            uniform_simplex = F.uniform_simplex_sampling(n_classes=self.ndim(), size=n_trials)
        proportion = np.clip(self.coverage(uniform_simplex), 0.0, 1.0)
        return proportion


class WithConfidenceABC(ABC):
    """
    Abstract class for confidence regions.
    """

    METHODS = ["intervals", "ellipse", "ellipse-clr"]

    @abstractmethod
    def quantify_conf(self, instances, confidence_level=None) -> tuple[np.ndarray, ConfidenceRegionABC]:
        """
        Adds the method `quantify_conf` to the interface. This method returns not only the point-estimate, but
        also the confidence region around it.

        :param instances: a np.ndarray of shape (n_instances, n_features,)
        :confidence_level: float in (0, 1)
        :return: a tuple (`point_estimate`, `conf_region`), where `point_estimate` is a np.ndarray of shape
            (n_classes,) and  `conf_region` is an object from :class:`ConfidenceRegionABC`
        """
        ...

    @classmethod
    def construct_region(cls, prev_estims, confidence_level=0.95, method="intervals"):
        """
        Construct a confidence region given many prevalence estimations.

        :param prev_estims: np.ndarray of shape (n_estims, n_classes)
        :param confidence_level: float, the confidence level for the region (default 0.95)
        :param method: str, indicates the method for constructing regions. Set to `intervals` for
            constructing confidence intervals (default), or to `ellipse` for constructing an
            ellipse in the probability simplex, or to `ellipse-clr` for constructing an ellipse
            in the Centered-Log Ratio (CLR) unconstrained space.
        """
        region = None
        if method == "intervals":
            region = ConfidenceIntervals(prev_estims, confidence_level=confidence_level)
        elif method == "ellipse":
            region = ConfidenceEllipseSimplex(prev_estims, confidence_level=confidence_level)
        elif method == "ellipse-clr":
            region = ConfidenceEllipseCLR(prev_estims, confidence_level=confidence_level)
        elif method == "hpd":
            if _bayesian.DEPENDENCIES_INSTALLED is False:
                raise ImportError(
                    "Auxiliary dependencies are required. Run `$ pip install quapy[bayes]` to install them."
                )
            region = HPDRegion1D(prev_estims, confidence_level=confidence_level)

        if region is None:
            raise NotImplementedError(f"unknown method {method}")

        return region


def _normalize_confidence_levels(confidence_level, default_confidence_level):
    if confidence_level is None:
        confidence_level = default_confidence_level

    levels = np.asarray(confidence_level, dtype=float)
    if levels.ndim == 0:
        level = float(levels)
        if not np.isfinite(level) or not 0.0 < level < 1.0:
            raise ValueError(f"confidence_level={level!r} must be in range (0, 1)")
        return level, False

    if levels.ndim != 1:
        raise ValueError("confidence_level must be a scalar or a one-dimensional array-like")
    if levels.size == 0:
        raise ValueError("confidence_level must contain at least one value")
    if not np.isfinite(levels).all() or not ((0.0 < levels) & (levels < 1.0)).all():
        raise ValueError("all confidence_level values must be in range (0, 1)")

    return [float(level) for level in levels], True


def simplex_volume(n):
    """
    Computes the volume of the n-dimensional simplex. For n classes, the corresponding volume
    is :meth:`simplex_volume(n-1)` since the simplex has one degree of freedom less.

    :param n: int, the dimensionality of the simplex
    :return: float, the volume of the n-dimensional simplex
    """
    return 1 / factorial(n)


def within_ellipse_prop(values, mean, prec_matrix, chi2_critical):
    """
    Checks the proportion of values that belong to the ellipse with center `mean` and precision matrix `prec_matrix`
    at a distance `chi2_critical`.

    :param values: a np.ndarray of shape (n_dim,) or (n_values, n_dim,)
    :param mean: a np.ndarray of shape (n_dim,) with the center of the ellipse
    :param prec_matrix: a np.ndarray with the precision matrix (inverse of the
        covariance matrix) of the ellipse. If this inverse cannot be computed
        then None must be passed
    :param chi2_critical: float, the chi2 critical value

    :return: float in [0,1], the fraction of values that are contained in the ellipse
        defined by the mean (center), the precision matrix (shape), and the chi2_critical value (distance).
        If `values` is only one value, then either 0. (not contained) or 1. (contained) is returned.
    """
    if prec_matrix is None:
        return 0.0

    diff = values - mean  # Mahalanobis distance

    d_M_squared = diff @ prec_matrix @ diff.T  # d_M^2
    if d_M_squared.ndim == 2:
        d_M_squared = np.diag(d_M_squared)

    within_elipse = d_M_squared <= chi2_critical

    if isinstance(within_elipse, np.ndarray):
        within_elipse = np.mean(within_elipse)

    return within_elipse * 1.0


class ConfidenceEllipseSimplex(ConfidenceRegionABC):
    """
    Instantiates a Confidence Ellipse in the probability simplex.

    :param X: np.ndarray of shape (n_bootstrap_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """

    def __init__(self, X, confidence_level=0.95):

        assert 0.0 < confidence_level < 1.0, f"{confidence_level=} must be in range(0,1)"

        X = np.asarray(X)

        self.mean_ = X.mean(axis=0)
        self.cov_ = np.cov(X, rowvar=False, ddof=1)

        try:
            self.precision_matrix_ = np.linalg.inv(self.cov_)
        except:
            self.precision_matrix_ = None

        self.dim = X.shape[-1]
        self.ddof = self.dim - 1

        # critical chi-square value
        self.confidence_level = confidence_level
        self.chi2_critical_ = chi2.ppf(confidence_level, df=self.ddof)

    def point_estimate(self):
        """
        Returns the point estimate, the center of the ellipse.

        :return: np.ndarray of shape (n_classes,)
        """
        return self.mean_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        return within_ellipse_prop(true_value, self.mean_, self.precision_matrix_, self.chi2_critical_)


class ConfidenceEllipseCLR(ConfidenceRegionABC):
    """
    Instantiates a Confidence Ellipse in the Centered-Log Ratio (CLR) space.

    :param X: np.ndarray of shape (n_bootstrap_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """

    def __init__(self, X, confidence_level=0.95):
        self.clr = CLRtransformation()
        Z = self.clr(X)
        self.mean_ = np.mean(X, axis=0)
        self.conf_region_clr = ConfidenceEllipseSimplex(Z, confidence_level=confidence_level)

    def point_estimate(self):
        """
        Returns the point estimate, the center of the ellipse.

        :return: np.ndarray of shape (n_classes,)
        """
        # The inverse of the CLR does not coincide with the true mean, because the geometric mean
        # requires smoothing the prevalence vectors and this affects the softmax (inverse);
        # return self.clr.inverse(self.mean_) # <- does not coincide
        return self.mean_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        transformed_values = self.clr(true_value)
        return self.conf_region_clr.coverage(transformed_values)


class ConfidenceIntervals(ConfidenceRegionABC):
    """
    Instantiates a region based on (independent) Confidence Intervals.

    :param X: np.ndarray of shape (n_bootstrap_samples, n_classes)
    :param confidence_level: float, the confidence level (default 0.95)
    """

    def __init__(self, X, confidence_level=0.95):
        assert 0 < confidence_level < 1, f"{confidence_level=} must be in range(0,1)"

        X = np.asarray(X)

        self.means_ = X.mean(axis=0)
        alpha = 1 - confidence_level
        low_perc = (alpha / 2.0) * 100
        high_perc = (1 - alpha / 2.0) * 100
        self.I_low, self.I_high = np.percentile(X, q=[low_perc, high_perc], axis=0)

    def point_estimate(self):
        """
        Returns the point estimate, the class-wise average of the bootstrapped estimates

        :return: np.ndarray of shape (n_classes,)
        """
        return self.means_

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """
        within_intervals = np.logical_and(self.I_low <= true_value, true_value <= self.I_high)
        within_all_intervals = np.all(within_intervals, axis=-1, keepdims=True)
        proportion = within_all_intervals.mean()

        return proportion


class HPDRegion1D(ConfidenceRegionABC):
    """
    Instantiates a Highest Posterior Density (HPD) region, based on posterior samples.

    :param X: np.ndarray of shape (n_samples, n_classes), the posterior samples
    :param confidence_level: float, the confidence level for the region (default 0.95)
    """

    def __init__(self, X, confidence_level=0.95):
        assert 0 < confidence_level < 1, f"{confidence_level=} must be in range(0,1)"
        self.X = np.asarray(X)
        assert self.X.ndim == 2 and self.X.shape[1] == 2, (
            f"HPDRegion1D only supports 1D (binary) samples, but got array with shape {X.shape}."
        )
        self.confidence_level = confidence_level
        sorted_X = np.sort(self.X[:, 1])
        m = max(1, int(np.ceil(self.confidence_level * len(sorted_X))))
        if m >= len(self.X):
            I_low = 0.0
            I_high = 1.0
        else:
            mids = np.concatenate([
                np.array([0.0]),
                0.5 * (sorted_X[:-1] + sorted_X[1:]),
                np.array([1.0]),
            ])
            widths = mids[m:] - mids[:-m]
            min_idx = np.argmin(widths)
            I_low = mids[min_idx]
            I_high = mids[min_idx + m]

        self.I_low = np.array([1 - I_high, I_low])
        self.I_high = np.array([1 - I_low, I_high])

    def point_estimate(self):
        """
        Returns the point estimate, the class-wise average of the posterior samples

        :return: np.ndarray of shape (n_classes,)
        """
        return self.X.mean(axis=0)

    def coverage(self, true_value):
        """
        Checks whether a value, or a sets of values, are contained in the confidence region. The method computes the
        fraction of these that are contained in the region, if more than one value is passed. If only one value is
        passed, then it either returns 1.0 or 0.0, for indicating the value is in the region or not, respectively.

        :param true_value: a np.ndarray of shape (n_classes,) or shape (n_values, n_classes,)
        :return: float in [0,1]
        """

        within_intervals = np.logical_and(self.I_low <= true_value, true_value <= self.I_high)
        within_all_intervals = np.all(within_intervals, axis=-1, keepdims=True)
        proportion = within_all_intervals.mean()

        return proportion


class CLRtransformation:
    """
    Centered log-ratio, from component analysis
    """

    def __call__(self, X, epsilon=1e-6):
        """
        Applies the CLR function to X thus mapping the instances, which are contained in `\\mathcal{R}^{n}` but
        actually lie on a `\\mathcal{R}^{n-1}` simplex, onto an unrestricted space in :math:`\\mathcal{R}^{n}`

        :param X: np.ndarray of (n_instances, n_dimensions) to be transformed
        :param epsilon: small float for prevalence smoothing
        :return: np.ndarray of (n_instances, n_dimensions), the CLR-transformed points
        """
        X = np.asarray(X)
        X = qp.error.smooth(X, epsilon)
        G = np.exp(np.mean(np.log(X), axis=-1, keepdims=True))  # geometric mean
        return np.log(X / G)

    def inverse(self, X):
        """
        Inverse function. However, clr.inverse(clr(X)) does not exactly coincide with X due to smoothing.

        :param X: np.ndarray of (n_instances, n_dimensions) to be transformed
        :return: np.ndarray of (n_instances, n_dimensions), the CLR-transformed points
        """
        return softmax(X, axis=-1)


class AggregativeBootstrap(WithConfidenceABC, AggregativeQuantifier):
    """
    Aggregative Bootstrap allows any AggregativeQuantifier to get confidence regions around
    point-estimates of class prevalence values. This method implements some optimizations for
    speeding up the computations, which are only possible due to the two phases of the aggregative
    quantifiers.

    During training, the bootstrap repetitions are only carried out over pre-classified training instances,
    after the classifier has been trained (only once), in order to train a series of aggregation
    functions (model-based approach).

    During inference, the bootstrap repetitions are applied to the pre-classified test instances.

    :param quantifier: an aggregative quantifier
    :para n_train_samples: int, the number of training resamplings (defaults to 1, set to > 1 to activate a
        model-based bootstrap approach)
    :para n_test_samples: int, the number of test resamplings (defaults to 500, set to > 1 to activate a
        population-based bootstrap approach)
    :param confidence_level: float, the confidence level for the confidence region (default 0.95)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param random_state: int for replicating samples, None (default) for non-replicable samples
    """

    def __init__(
        self,
        quantifier: AggregativeQuantifier,
        n_train_samples=1,
        n_test_samples=500,
        confidence_level=0.95,
        region="intervals",
        random_state=None,
    ):

        assert isinstance(quantifier, AggregativeQuantifier), (
            f"base quantifier does not seem to be an instance of {AggregativeQuantifier.__name__}"
        )
        assert n_train_samples >= 1, f"{n_train_samples=} must be >= 1"
        assert n_test_samples >= 1, f"{n_test_samples=} must be >= 1"
        assert n_test_samples > 1 or n_train_samples > 1, f"either {n_test_samples=} or {n_train_samples=} must be >1"

        self.quantifier = quantifier
        self.n_train_samples = n_train_samples
        self.n_test_samples = n_test_samples
        self.confidence_level = confidence_level
        self.region = region
        self.random_state = random_state

    def aggregation_fit(self, classif_predictions, labels):
        data = LabelledCollection(classif_predictions, labels, classes=self.classes_)
        self.quantifiers = []
        if self.n_train_samples == 1:
            self.quantifier.aggregation_fit(classif_predictions, labels)
            self.quantifiers.append(self.quantifier)
        else:
            # model-based bootstrap (only on the aggregative part)
            n_examples = len(data)
            full_index = np.arange(n_examples)
            with qp.util.temp_seed(self.random_state):
                for i in range(self.n_train_samples):
                    quantifier = copy.deepcopy(self.quantifier)
                    index = resample(full_index, n_samples=n_examples)
                    classif_predictions_i = classif_predictions.sampling_from_index(index)
                    data_i = data.sampling_from_index(index)
                    quantifier.aggregation_fit(classif_predictions_i, data_i)
                    self.quantifiers.append(quantifier)
        return self

    def aggregate(self, classif_predictions: np.ndarray):
        prev_mean, self.confidence = self.aggregate_conf(classif_predictions)
        return prev_mean

    def aggregate_conf(self, classif_predictions: np.ndarray, confidence_level=None):
        if confidence_level is None:
            confidence_level = self.confidence_level

        n_samples = classif_predictions.shape[0]
        prevs = []
        with qp.util.temp_seed(self.random_state):
            for quantifier in self.quantifiers:
                for i in range(self.n_test_samples):
                    sample_i = resample(classif_predictions, n_samples=n_samples)
                    prev_i = quantifier.aggregate(sample_i)
                    prevs.append(prev_i)

        conf = WithConfidenceABC.construct_region(prevs, confidence_level, method=self.region)
        prev_estim = conf.point_estimate()

        return prev_estim, conf

    def fit(self, X, y):
        self.quantifier._check_init_parameters()
        classif_predictions, labels = self.quantifier.classifier_fit_predict(X, y)
        self.aggregation_fit(classif_predictions, labels)
        return self

    def quantify_conf(self, instances, confidence_level=None) -> tuple[np.ndarray, ConfidenceRegionABC]:
        predictions = self.quantifier.classify(instances)
        return self.aggregate_conf(predictions, confidence_level=confidence_level)

    @property
    def classifier(self):
        return self.quantifier.classifier

    def _classifier_method(self):
        return self.quantifier._classifier_method()


class BayesianCC(AggregativeCrispQuantifier, WithConfidenceABC):
    """
    `Bayesian quantification <https://arxiv.org/abs/2302.09159>`_ method,
    which is a variant of :class:`ACC` that calculates the posterior probability distribution
    over the prevalence vectors, rather than providing a point estimate obtained
    by matrix inversion.

    Can be used to diagnose degeneracy in the predictions visible when the confusion
    matrix has high condition number or to quantify uncertainty around the point estimate.

    This method relies on extra dependencies, which have to be installed via:
    `$ pip install quapy[bayes]`

    :param classifier: a scikit-learn's BaseEstimator, or None, in which case the classifier is taken to be
        the one indicated in `qp.environ['DEFAULT_CLS']`
    :param val_split:  specifies the data used for generating classifier predictions. This specification
        can be made as float in (0, 1) indicating the proportion of stratified held-out validation set to
        be extracted from the training set; or as an integer (default 5), indicating that the predictions
        are to be generated in a `k`-fold cross-validation manner (with this integer indicating the value
        for `k`); or as a tuple `(X,y)` defining the specific set of data to use for validation. Set to
        None when the method does not require any validation data, in order to avoid that some portion of
        the training data be wasted.
    :param num_warmup: number of warmup iterations for the MCMC sampler (default 500)
    :param num_samples: number of samples to draw from the posterior (default 1000)
    :param mcmc_seed: random seed for the MCMC sampler (default 0)
    :param confidence_level: float in [0,1] to construct a confidence region around the point estimate (default 0.95)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param backend: string, set to `nuts` for the original NumPyro NUTS sampler (default), or to
        `binary_grid` for a fast binary-only grid approximation of the marginal prevalence posterior.
    :param cache_posteriors: bool, whether to cache posterior samples by predicted-label counts.
    :param q_grid_size: int, number of prevalence grid points used by `binary_grid`.
    :param posterior_conditional_samples: int, number of TPR/FPR samples used by `binary_grid` to integrate
        validation uncertainty.
    :param posterior_seed: int, random seed used by `binary_grid` for conditional TPR/FPR samples.
    """

    def __init__(
        self,
        classifier: BaseEstimator | None = None,
        fit_classifier=True,
        val_split: int = 5,
        num_warmup: int = 500,
        num_samples: int = 1_000,
        mcmc_seed: int = 0,
        confidence_level: float = 0.95,
        region: Literal["intervals", "ellipse", "ellipse-clr"] = "intervals",
        backend: Literal["nuts", "binary_grid"] = "nuts",
        cache_posteriors: bool = False,
        q_grid_size: int = 1001,
        posterior_conditional_samples: int = 4096,
        posterior_seed: int = 0,
    ):

        if num_warmup <= 0:
            raise ValueError(f"parameter {num_warmup=} must be a positive integer")
        if num_samples <= 0:
            raise ValueError(f"parameter {num_samples=} must be a positive integer")
        if backend not in {"nuts", "binary_grid"}:
            raise ValueError("backend must be one of {'nuts', 'binary_grid'}")
        if q_grid_size <= 2:
            raise ValueError("q_grid_size must be > 2")
        if posterior_conditional_samples <= 0:
            raise ValueError("posterior_conditional_samples must be > 0")

        if backend == "nuts" and _bayesian.DEPENDENCIES_INSTALLED is False:
            raise ImportError("Auxiliary dependencies are required. Run `$ pip install quapy[bayes]` to install them.")

        super().__init__(classifier, fit_classifier, val_split)
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.mcmc_seed = mcmc_seed
        self.confidence_level = confidence_level
        self.region = region
        self.backend = backend
        self.cache_posteriors = bool(cache_posteriors)
        self.q_grid_size = int(q_grid_size)
        self.posterior_conditional_samples = int(posterior_conditional_samples)
        self.posterior_seed = int(posterior_seed)

        # Array of shape (n_classes, n_predicted_classes,) where entry (y, c) is the number of instances
        # labeled as class y and predicted as class c.
        # By default, this array is set to None and later defined as part of the `aggregation_fit` phase
        self._n_and_c_labeled = None

        # Dictionary with posterior samples, set when `aggregate` is provided.
        self._samples = None
        self._posterior_cache = {}
        self._binary_grid_conditionals = None

    def aggregation_fit(self, classif_predictions, labels):
        """
        Estimates the misclassification rates.

        :param classif_predictions: array-like with the label predictions returned by the classifier
        :param labels: array-like with the true labels associated to each classifier prediction
        """
        pred_labels = classif_predictions
        true_labels = labels
        self._n_and_c_labeled = confusion_matrix(
            y_true=true_labels,
            y_pred=pred_labels,
            labels=self.classifier.classes_,
        ).astype(float)
        if self.backend == "binary_grid" and self._n_and_c_labeled.shape != (2, 2):
            raise ValueError("backend='binary_grid' is only supported for binary classification problems")
        self._posterior_cache.clear()
        self._binary_grid_conditionals = None

    def _posterior_cache_key(self, n_c_unlabeled: np.ndarray):
        return tuple(np.asarray(n_c_unlabeled, dtype=int).tolist())

    def _binary_confusion_beta_params(self):
        if self._n_and_c_labeled is None:
            raise ValueError("aggregation_fit must be called before sampling")
        if self._n_and_c_labeled.shape != (2, 2):
            raise ValueError("backend='binary_grid' is only supported for binary classification problems")

        tn = self._n_and_c_labeled[0, 0]
        fp = self._n_and_c_labeled[0, 1]
        fn = self._n_and_c_labeled[1, 0]
        tp = self._n_and_c_labeled[1, 1]
        return tp + 1.0, fn + 1.0, fp + 1.0, tn + 1.0

    def _get_binary_grid_conditionals(self):
        if self._binary_grid_conditionals is not None:
            return self._binary_grid_conditionals

        tpr_alpha, tpr_beta, fpr_alpha, fpr_beta = self._binary_confusion_beta_params()
        rng = np.random.default_rng(self.posterior_seed)
        n = self.posterior_conditional_samples
        tpr = rng.beta(tpr_alpha, tpr_beta, size=n)
        fpr = rng.beta(fpr_alpha, fpr_beta, size=n)
        self._binary_grid_conditionals = tpr, fpr
        return self._binary_grid_conditionals

    def _sample_binary_grid_posterior(self, n_c_unlabeled: np.ndarray) -> dict:
        n_c_unlabeled = np.asarray(n_c_unlabeled, dtype=int)
        n = int(n_c_unlabeled.sum())
        k = int(n_c_unlabeled[1])
        if n <= 0:
            raise ValueError("cannot sample posterior for an empty unlabeled sample")

        q_grid = np.linspace(0.0, 1.0, self.q_grid_size)
        tpr, fpr = self._get_binary_grid_conditionals()
        prob_c_pos = fpr[:, None] * (1.0 - q_grid[None, :]) + tpr[:, None] * q_grid[None, :]
        prob_c_pos = np.clip(prob_c_pos, 1e-12, 1.0 - 1e-12)

        log_comb = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
        log_likelihood = log_comb + k * np.log(prob_c_pos) + (n - k) * np.log1p(-prob_c_pos)
        log_weights = logsumexp(log_likelihood, axis=0) - np.log(len(tpr))
        log_weights -= logsumexp(log_weights)
        weights = np.exp(log_weights)

        if not np.isfinite(weights).all() or weights.sum() <= 0:
            weights = np.ones_like(q_grid) / len(q_grid)

        cdf = np.cumsum(weights)
        cdf[-1] = 1.0
        quantiles = (np.arange(self.num_samples, dtype=float) + 0.5) / self.num_samples
        q_samples = q_grid[np.searchsorted(cdf, quantiles, side="left")]

        conditional_seed = (self.posterior_seed + 1_000_003 * k + 9_176 * n) % (2**32)
        conditional_rng = np.random.default_rng(conditional_seed)
        conditional_idx = conditional_rng.integers(0, len(tpr), size=self.num_samples)
        tpr_samples = tpr[conditional_idx]
        fpr_samples = fpr[conditional_idx]
        p_test_y = F.as_binary_prevalence(q_samples)
        p_c_cond_y = np.stack(
            [
                np.stack([1.0 - fpr_samples, fpr_samples], axis=1),
                np.stack([1.0 - tpr_samples, tpr_samples], axis=1),
            ],
            axis=1,
        )
        p_test_c = np.einsum("syc,sy->sc", p_c_cond_y, p_test_y)
        return {
            _bayesian.P_TEST_Y: p_test_y,
            _bayesian.P_C_COND_Y: p_c_cond_y,
            _bayesian.P_TEST_C: p_test_c,
        }

    def sample_from_posterior(self, classif_predictions):
        if self._n_and_c_labeled is None:
            raise ValueError("aggregation_fit must be called before sample_from_posterior")

        n_c_unlabeled = F.counts_from_labels(classif_predictions, self.classifier.classes_).astype(float)
        cache_key = self._posterior_cache_key(n_c_unlabeled)
        if self.cache_posteriors and cache_key in self._posterior_cache:
            self._samples = self._posterior_cache[cache_key]
            return self._samples

        if self.backend == "nuts":
            self._samples = _bayesian.sample_posterior(
                n_c_unlabeled=n_c_unlabeled,
                n_y_and_c_labeled=self._n_and_c_labeled,
                num_warmup=self.num_warmup,
                num_samples=self.num_samples,
                seed=self.mcmc_seed,
            )
        elif self.backend == "binary_grid":
            self._samples = self._sample_binary_grid_posterior(n_c_unlabeled)
        else:
            raise RuntimeError(f"unexpected backend {self.backend!r}")

        if self.cache_posteriors:
            self._posterior_cache[cache_key] = self._samples
        return self._samples

    def get_prevalence_samples(self):
        if self._samples is None:
            raise ValueError("sample_from_posterior must be called before get_prevalence_samples")
        return self._samples[_bayesian.P_TEST_Y]

    def get_conditional_probability_samples(self):
        if self._samples is None:
            raise ValueError("sample_from_posterior must be called before get_conditional_probability_samples")
        return self._samples[_bayesian.P_C_COND_Y]

    def aggregate(self, classif_predictions):
        samples = self.sample_from_posterior(classif_predictions)[_bayesian.P_TEST_Y]
        return np.asarray(samples.mean(axis=0), dtype=float)

    def quantify_conf(self, instances, confidence_level=None) -> tuple[np.ndarray, ConfidenceRegionABC]:
        if confidence_level is None:
            confidence_level = self.confidence_level
        classif_predictions = self.classify(instances)
        point_estimate = self.aggregate(classif_predictions)
        samples = self.get_prevalence_samples()  # available after calling "aggregate" function
        region = WithConfidenceABC.construct_region(samples, confidence_level=confidence_level, method=self.region)
        return point_estimate, region


class _PushdownACCBase(AggregativeQuantifier, BinaryQuantifier, WithConfidenceABC, metaclass=ABCMeta):
    SUPPORT_STRATEGIES = {"clip", "reject_small_denominator", "regularize_denominator"}
    SUMMARIES = {"mean", "mode", "plug_in"}
    TRANSFER_DISTANCES = {"fisher", "euclidean"}

    def __init__(
        self,
        classifier: BaseEstimator | None = None,
        fit_classifier=True,
        val_split: int | float | tuple = 5,
        beta_prior: float = 0.5,
        denominator_epsilon: float = 1e-6,
        support_strategy: Literal["clip", "reject_small_denominator", "regularize_denominator"] = "clip",
        summary: Literal["mean", "mode", "plug_in", "rounded_mean"] = "mean",
        num_posterior_samples: int = 20_000,
        posterior_seed: int = 0,
        sampling_backend: Literal["auto", "numpy", "jax"] = "auto",
        q_grid_size: int = 1001,
        confidence_level: float = 0.95,
        region: Literal["intervals", "ellipse", "ellipse-clr", "hpd"] = "hpd",
        transfer_epsilon: float = 0.0,
        transfer_distance: Literal["fisher", "euclidean"] = "fisher",
    ):
        """
        Initializes the _PushdownACCBase instance.

        :param classifier: BaseEstimator, The classifier to use.
        :param fit_classifier: bool, Whether to fit the classifier. Defaults to True.
        :param val_split: int | float | tuple, The validation split. Defaults to 5.
        :param beta_prior: float, The beta prior. Defaults to 0.5.
        :param denominator_epsilon: float, The epsilon value for the denominator. Defaults to 1e-6.
        :param support_strategy: Literal["clip", "reject_small_denominator", "regularize_denominator"], The support strategy used for sampling from the prevalence distribution. Defaults to "clip".
        :param summary: Literal["mean", "mode", "plug_in", "rounded_mean"], How the posterior should be summarized. Defaults to "mean".
        :param num_posterior_samples: int, The number of posterior samples. Defaults to 20_000.
        :param posterior_seed: int, The seed for the posterior sampling. Defaults to 0.
        :param sampling_backend: Literal["auto", "numpy", "jax"], The sampling backend. Defaults to "auto".
        :param q_grid_size: int, The size of the q grid used if summary = "mode". Defaults to 1001.
        :param confidence_level: float, The confidence level for the confidence region. Defaults to 0.95.
        :param region: Literal["intervals", "ellipse", "ellipse-clr", "hpd"], The method for constructing
            confidence regions. Set to `intervals` for constructing confidence intervals (default), or to
            `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
            constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
        :param transfer_epsilon: float, Maximum source-to-target confusion-rate transfer radius. Defaults to 0.0,
            which preserves ordinary Pushdown-ACC/PACC behavior.
        :param transfer_distance: Literal["fisher", "euclidean"], Distance used by the bounded transfer kernel.
        """
        super().__init__(classifier, fit_classifier, val_split)
        self.beta_prior = float(beta_prior)
        self.denominator_epsilon = float(denominator_epsilon)
        self.support_strategy = support_strategy
        self.summary = summary
        self.num_posterior_samples = int(num_posterior_samples)
        self.posterior_seed = int(posterior_seed)
        self.sampling_backend = sampling_backend
        self.q_grid_size = int(q_grid_size)
        self._beta_params: dict | None = None
        self.confidence_level = confidence_level
        self.region = region
        self.transfer_epsilon = float(transfer_epsilon)
        self.transfer_distance = transfer_distance
        self.transfer_acceptance_rate_ = 1.0

    def _check_init_parameters(self):
        if self.beta_prior <= 0:
            raise ValueError("beta prior must be > 0")
        if self.denominator_epsilon <= 0:
            raise ValueError("denominator_epsilon must be > 0")
        if self.support_strategy not in self.SUPPORT_STRATEGIES:
            raise ValueError(
                f"unknown support_strategy={self.support_strategy!r}; valid={sorted(self.SUPPORT_STRATEGIES)}"
            )
        if self.summary not in self.SUMMARIES:
            raise ValueError(f"unknown summary={self.summary!r}; valid={sorted(self.SUMMARIES)}")
        if self.num_posterior_samples <= 0:
            raise ValueError("num_posterior_samples must be > 0")
        if self.q_grid_size <= 2:
            raise ValueError("q_grid_size must be > 2")
        if self.sampling_backend not in {"auto", "numpy", "jax"}:
            raise ValueError("sampling_backend must be one of {'auto', 'numpy', 'jax'}")
        if self.transfer_epsilon < 0:
            raise ValueError("transfer_epsilon must be >= 0")
        if self.transfer_distance not in self.TRANSFER_DISTANCES:
            raise ValueError(
                f"unknown transfer_distance={self.transfer_distance!r}; valid={sorted(self.TRANSFER_DISTANCES)}"
            )

    def fit(self, X, y):
        self._check_binary(y, self.__class__.__name__)
        return super().fit(X, y)

    def _sample_beta_pair(self):
        params: dict = self._beta_params  # ty:ignore[invalid-assignment]
        a_tpr = params["tpr_alpha"]
        b_tpr = params["tpr_beta"]
        a_fpr = params["fpr_alpha"]
        b_fpr = params["fpr_beta"]
        n = self.num_posterior_samples

        use_jax = self.sampling_backend == "jax" or (self.sampling_backend == "auto" and JAX_AVAILABLE)
        if use_jax and JAX_AVAILABLE:
            key = jrandom.PRNGKey(self.posterior_seed)
            key_tpr, key_fpr = jrandom.split(key, 2)
            p_plus = np.asarray(jrandom.beta(key_tpr, a_tpr, b_tpr, shape=(n,)), dtype=float)
            p_minus = np.asarray(jrandom.beta(key_fpr, a_fpr, b_fpr, shape=(n,)), dtype=float)
            backend = "jax"
        else:
            rng = np.random.default_rng(self.posterior_seed)
            p_plus = rng.beta(a_tpr, b_tpr, size=n)
            p_minus = rng.beta(a_fpr, b_fpr, size=n)
            backend = "numpy"

        if self.transfer_epsilon > 0:
            rng = np.random.default_rng((self.posterior_seed + 1_000_003) % (2**32))
            p_plus, p_minus = self._sample_target_rate_pair(p_plus, p_minus, rng)
            backend = f"{backend}+{self.transfer_distance}_transfer"
        else:
            self.transfer_acceptance_rate_ = 1.0

        return p_plus, p_minus, backend

    def _sample_target_rate_pair(self, p_plus, p_minus, rng):
        if self.transfer_distance == "fisher":
            return self._sample_target_rate_pair_fisher(p_plus, p_minus, rng)
        if self.transfer_distance == "euclidean":
            return self._sample_target_rate_pair_euclidean(p_plus, p_minus, rng)
        raise RuntimeError(f"unexpected transfer distance {self.transfer_distance}")

    def _sample_transfer_delta(self, size: int, rng):
        u = rng.uniform(0.0, 1.0, size=size)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=size)
        rho = self.transfer_epsilon * np.sqrt(u)
        return rho * np.cos(phi), rho * np.sin(phi)

    def _sample_target_rate_pair_fisher(self, p_plus, p_minus, rng):
        theta_plus = 2.0 * np.arcsin(np.sqrt(p_plus))
        theta_minus = 2.0 * np.arcsin(np.sqrt(p_minus))
        target_plus = np.empty_like(p_plus, dtype=float)
        target_minus = np.empty_like(p_minus, dtype=float)
        pending = np.ones_like(p_plus, dtype=bool)
        proposed = 0

        while np.any(pending):
            idx = np.flatnonzero(pending)
            proposed += len(idx)
            delta_plus, delta_minus = self._sample_transfer_delta(len(idx), rng)
            cand_plus = theta_plus[idx] + delta_plus
            cand_minus = theta_minus[idx] + delta_minus
            accepted = (0.0 <= cand_plus) & (cand_plus <= np.pi) & (0.0 <= cand_minus) & (cand_minus <= np.pi)
            if np.any(accepted):
                accepted_idx = idx[accepted]
                target_plus[accepted_idx] = np.sin(cand_plus[accepted] / 2.0) ** 2
                target_minus[accepted_idx] = np.sin(cand_minus[accepted] / 2.0) ** 2
                pending[accepted_idx] = False

        self.transfer_acceptance_rate_ = float(len(p_plus) / proposed) if proposed else 1.0
        return target_plus, target_minus

    def _sample_target_rate_pair_euclidean(self, p_plus, p_minus, rng):
        target_plus = np.empty_like(p_plus, dtype=float)
        target_minus = np.empty_like(p_minus, dtype=float)
        pending = np.ones_like(p_plus, dtype=bool)
        proposed = 0

        while np.any(pending):
            idx = np.flatnonzero(pending)
            proposed += len(idx)
            delta_plus, delta_minus = self._sample_transfer_delta(len(idx), rng)
            cand_plus = p_plus[idx] + delta_plus
            cand_minus = p_minus[idx] + delta_minus
            accepted = (0.0 <= cand_plus) & (cand_plus <= 1.0) & (0.0 <= cand_minus) & (cand_minus <= 1.0)
            if np.any(accepted):
                accepted_idx = idx[accepted]
                target_plus[accepted_idx] = cand_plus[accepted]
                target_minus[accepted_idx] = cand_minus[accepted]
                pending[accepted_idx] = False

        self.transfer_acceptance_rate_ = float(len(p_plus) / proposed) if proposed else 1.0
        return target_plus, target_minus

    def _transform_q(self, q_hat_c, p_plus, p_minus):
        p_plus = np.asarray(p_plus, dtype=float)
        p_minus = np.asarray(p_minus, dtype=float)
        den = p_plus - p_minus
        eps = self.denominator_epsilon

        finite = np.isfinite(p_plus) & np.isfinite(p_minus)
        valid_den = np.abs(den) >= eps

        if self.support_strategy == "regularize_denominator":
            num = q_hat_c - p_minus
            den = np.where(valid_den, den, np.sign(den) * eps)
            den = np.where(np.abs(den) > 0, den, np.where(num < 0.0, -eps, eps))
            q = num / den
            return np.clip(q, 0.0, 1.0), finite

        q = np.empty_like(den, dtype=float)
        q.fill(np.nan)
        safe_den = np.where(valid_den, den, np.nan)
        q = (q_hat_c - p_minus) / safe_den

        if self.support_strategy == "clip":
            q = np.clip(np.nan_to_num(q, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
            return q, finite

        in_support = (q >= 0.0) & (q <= 1.0)
        if self.support_strategy == "reject_small_denominator":
            valid = finite & valid_den & in_support
            return q, valid

        raise RuntimeError(f"unexpected support strategy {self.support_strategy}")

    def _plug_in_estimate(self, q_hat_c):
        params = self._beta_params
        tpr_mean = params["tpr_alpha"] / (params["tpr_alpha"] + params["tpr_beta"])  # ty:ignore[not-subscriptable]
        fpr_mean = params["fpr_alpha"] / (params["fpr_alpha"] + params["fpr_beta"])  # ty:ignore[not-subscriptable]
        q_arr, valid = self._transform_q(q_hat_c, np.asarray([tpr_mean]), np.asarray([fpr_mean]))
        q = float(q_arr[0])
        if not np.isfinite(q):
            q = q_hat_c
        q = float(np.clip(q, 0.0, 1.0))
        self.posterior_q_samples_ = None
        return q

    @abstractmethod
    def _predicted_positive_prevalence(self, classif_predictions: np.ndarray) -> np.ndarray: ...

    def sample_from_posterior(self, classif_predictions: np.ndarray) -> np.ndarray:
        if self._beta_params is None:
            raise ValueError("aggregation_fit must be called before sample_from_posterior")

        q_hat_c = self._predicted_positive_prevalence(classif_predictions)

        p_plus, p_minus, backend = self._sample_beta_pair()
        q_samples, valid = self._transform_q(q_hat_c, p_plus, p_minus)
        valid_q = q_samples[valid]

        if valid_q.size == 0:
            q = self._plug_in_estimate(q_hat_c)
            return np.asarray([q], dtype=float)

        return valid_q

    def summarize_posterior_samples(self, q_samples: np.ndarray):
        if self.summary == "mean":
            q = float(np.mean(q_samples))
        elif self.summary == "mode":
            bins = np.linspace(0.0, 1.0, self.q_grid_size)
            hist, edges = np.histogram(q_samples, bins=bins)
            idx = int(np.argmax(hist))
            q = float((edges[idx] + edges[idx + 1]) / 2.0)
        else:
            raise RuntimeError(f"unexpected summary {self.summary}")
        return float(np.clip(q, 0.0, 1.0))

    def aggregate(self, classif_predictions: np.ndarray):
        q_samples = self.sample_from_posterior(classif_predictions)
        q = self.summarize_posterior_samples(q_samples)
        return F.as_binary_prevalence(q)

    @overload
    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: float | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC]: ...

    @overload
    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: list[float] | np.ndarray
    ) -> tuple[np.ndarray, list[ConfidenceRegionABC]]: ...

    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: float | list[float] | np.ndarray | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC | list[ConfidenceRegionABC]]:
        confidence_level, multiple_confidence_levels = _normalize_confidence_levels(
            confidence_level, self.confidence_level
        )
        q_samples = self.sample_from_posterior(classif_predictions)
        q = self.summarize_posterior_samples(q_samples)
        q_samples = F.as_binary_prevalence(q_samples)
        q = F.as_binary_prevalence(q)
        if multiple_confidence_levels:
            region = [
                WithConfidenceABC.construct_region(q_samples, confidence_level=level, method=self.region)
                for level in confidence_level
            ]
        else:
            region = WithConfidenceABC.construct_region(
                q_samples, confidence_level=confidence_level, method=self.region
            )
        return q, region

    @overload
    def quantify_conf(
        self, instances, confidence_level: float | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC]: ...

    @overload
    def quantify_conf(
        self, instances, confidence_level: list[float] | np.ndarray
    ) -> tuple[np.ndarray, list[ConfidenceRegionABC]]: ...

    def quantify_conf(
        self, instances, confidence_level: float | list[float] | np.ndarray | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC | list[ConfidenceRegionABC]]:
        classif_predictions = self.classify(instances)
        return self.aggregate_conf(classif_predictions, confidence_level=confidence_level)


class PushdownACC(AggregativeCrispQuantifier, _PushdownACCBase):
    """
    Uncertainty-propagating ACC for crisp classifiers.

    Pushdown-ACC conditions on the observed predicted-label prevalence in the
    unlabeled sample and propagates posterior uncertainty in TPR/FPR through the
    ordinary binary ACC inverse. The posterior support is continuous because the
    random variables are the validation-induced rates, not the finite-sample
    number of positives in the test sample.

    This method is best interpreted as a calibration-uncertainty posterior for a
    fixed test sample statistic Q(Y_hat), not as an exact finite-sample posterior
    over the realizable grid {0/m, ..., m/m}.

    The method supports summary modes:
      - mean: Monte Carlo posterior mean of prevalence (default)
      - mode: histogram mode over Monte Carlo samples
      - plug_in: deterministic transform of posterior means
    """

    def _predicted_positive_prevalence(self, classif_predictions):
        preds = np.asarray(classif_predictions)
        pos = self.classifier.classes_[1]
        return float(np.mean(preds == pos))

    def aggregation_fit(self, classif_predictions, labels):
        if classif_predictions is None or labels is None:
            raise ValueError(
                f"{self.__class__.__name__} requires validation predictions. "
                "Set val_split to int/float/tuple, or pass validation data explicitly."
            )

        labels = np.asarray(labels)
        preds = np.asarray(classif_predictions)
        pos = self.classifier.classes_[1]

        tp = float(np.sum((labels == pos) & (preds == pos)))
        fn = float(np.sum((labels == pos) & (preds != pos)))
        fp = float(np.sum((labels != pos) & (preds == pos)))
        tn = float(np.sum((labels != pos) & (preds != pos)))

        self._beta_params = {
            "tpr_alpha": tp + self.beta_prior,
            "tpr_beta": fn + self.beta_prior,
            "fpr_alpha": fp + self.beta_prior,
            "fpr_beta": tn + self.beta_prior,
        }
        return self


def _round_probability_mass_to_counts(probability_mass: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("count must be a positive integer")

    probability_mass = np.asarray(probability_mass, dtype=float)
    if probability_mass.ndim != 1:
        raise ValueError("probability_mass must be a one-dimensional array")
    if not np.isfinite(probability_mass).all():
        raise ValueError("probability_mass must contain only finite values")

    probability_mass = np.clip(probability_mass, 0.0, None)
    total = float(probability_mass.sum())
    if total <= 0:
        raise ValueError("probability_mass must have positive sum")
    probability_mass = probability_mass / total

    rescaled = probability_mass * count
    counts = np.floor(rescaled).astype(int)
    missing = int(count - counts.sum())
    if missing > 0:
        order = np.argsort(-(rescaled - counts), kind="stable")
        counts[order[:missing]] += 1
    return counts


def _log_beta_binomial_pmf(k, n: int, alpha: float, beta: float) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    log_pmf = np.full_like(k, -np.inf, dtype=float)
    valid = (0 <= k) & (k <= n) & np.isfinite(k)
    if not np.any(valid):
        return log_pmf

    k_valid = k[valid]
    log_choose = gammaln(n + 1.0) - gammaln(k_valid + 1.0) - gammaln(n - k_valid + 1.0)
    log_beta_num = gammaln(k_valid + alpha) + gammaln(n - k_valid + beta) - gammaln(n + alpha + beta)
    log_beta_den = gammaln(alpha) + gammaln(beta) - gammaln(alpha + beta)
    log_pmf[valid] = log_choose + log_beta_num - log_beta_den
    return log_pmf


def _log_beta_binomial_convolution_pmf(
    predicted_positive_count: int,
    true_positive_count: int,
    sample_size: int,
    tpr_alpha: float,
    tpr_beta: float,
    fpr_alpha: float,
    fpr_beta: float,
) -> float:
    if not 0 <= true_positive_count <= sample_size:
        return float("-inf")
    if not 0 <= predicted_positive_count <= sample_size:
        return float("-inf")

    false_count = sample_size - true_positive_count
    u_min = max(0, predicted_positive_count - false_count)
    u_max = min(true_positive_count, predicted_positive_count)
    if u_min > u_max:
        return float("-inf")

    u = np.arange(u_min, u_max + 1, dtype=float)
    log_terms = _log_beta_binomial_pmf(u, true_positive_count, tpr_alpha, tpr_beta) + _log_beta_binomial_pmf(
        predicted_positive_count - u,
        false_count,
        fpr_alpha,
        fpr_beta,
    )
    return float(logsumexp(log_terms))


class DiscretePushdownACC(PushdownACC):
    """
    Discrete-support variant of Pushdown-ACC.

    This method keeps the Pushdown-ACC calibration model but evaluates a
    posterior mass function on the finite grid {0/m, ..., m/m}. Its likelihood
    treats the observed number of predicted positives as a binomial count with
    marginal success probability FPR + q(TPR-FPR). This makes the returned point
    estimate and confidence regions live on the realizable finite-sample grid,
    while preserving the existing grid-posterior behavior.

    For the exact finite-sample posterior over the true positive count J, see
    :class:`FiniteSamplePushdownACC`.
    """

    def _predicted_positive_count(self, classif_predictions: np.ndarray) -> tuple[int, int]:
        preds = np.asarray(classif_predictions)
        if preds.ndim != 1:
            raise ValueError(f"{self.__class__.__name__} expects crisp predictions with shape (n,)")
        pos = self.classifier.classes_[1]
        return int(np.sum(preds == pos)), int(len(preds))

    def _discrete_prevalence_posterior(self, classif_predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._beta_params is None:
            raise ValueError("aggregation_fit must be called before computing the discrete posterior")

        positive_count, sample_size = self._predicted_positive_count(classif_predictions)
        if sample_size <= 0:
            raise ValueError("cannot quantify an empty sample")

        grid = np.arange(sample_size + 1, dtype=float) / sample_size
        p_plus, p_minus, _ = self._sample_beta_pair()
        finite = np.isfinite(p_plus) & np.isfinite(p_minus)
        p_plus = np.asarray(p_plus[finite], dtype=float)
        p_minus = np.asarray(p_minus[finite], dtype=float)
        if len(p_plus) == 0:
            raise ValueError("no finite TPR/FPR samples available for the discrete posterior")

        log_mass = np.empty_like(grid)
        chunk_size = 2048
        for start in range(0, len(grid), chunk_size):
            stop = min(start + chunk_size, len(grid))
            q = grid[start:stop]
            theta = p_minus[:, None] + q[None, :] * (p_plus[:, None] - p_minus[:, None])
            theta = np.clip(theta, 0.0, 1.0)

            with np.errstate(divide="ignore", invalid="ignore"):
                if positive_count == 0:
                    positive_term = 0.0
                else:
                    positive_term = positive_count * np.log(theta)
                negative_count = sample_size - positive_count
                if negative_count == 0:
                    negative_term = 0.0
                else:
                    negative_term = negative_count * np.log1p(-theta)

            log_terms = positive_term + negative_term
            log_mass[start:stop] = logsumexp(log_terms, axis=0) - np.log(len(p_plus))

        log_norm = logsumexp(log_mass)
        if not np.isfinite(log_norm):
            raise ValueError("discrete posterior has no finite mass")

        posterior_mass = np.exp(log_mass - log_norm)
        return grid, posterior_mass

    def _summarize_discrete_posterior(self, grid: np.ndarray, posterior_mass: np.ndarray) -> float:
        if self.summary == "mode":
            return float(grid[int(np.argmax(posterior_mass))])
        if self.summary == "mean":
            sample_size = len(grid) - 1
            posterior_mean_count = float(np.sum(grid * posterior_mass) * sample_size)
            count = int(np.clip(np.floor(posterior_mean_count + 0.5), 0, sample_size))
            return float(grid[count])
        raise RuntimeError(f"unexpected summary {self.summary}")

    def _posterior_mass_to_samples(self, grid: np.ndarray, posterior_mass: np.ndarray) -> np.ndarray:
        counts = _round_probability_mass_to_counts(posterior_mass, count=int(self.num_posterior_samples))
        return np.repeat(grid, counts)

    def aggregate(self, classif_predictions: np.ndarray):
        grid, posterior_mass = self._discrete_prevalence_posterior(classif_predictions)
        q = self._summarize_discrete_posterior(grid, posterior_mass)
        return F.as_binary_prevalence(q)

    @overload
    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: float | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC]: ...

    @overload
    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: list[float] | np.ndarray
    ) -> tuple[np.ndarray, list[ConfidenceRegionABC]]: ...

    def aggregate_conf(
        self, classif_predictions: np.ndarray, confidence_level: float | list[float] | np.ndarray | None = None
    ) -> tuple[np.ndarray, ConfidenceRegionABC | list[ConfidenceRegionABC]]:
        confidence_level, multiple_confidence_levels = _normalize_confidence_levels(
            confidence_level, self.confidence_level
        )
        grid, posterior_mass = self._discrete_prevalence_posterior(classif_predictions)
        q = self._summarize_discrete_posterior(grid, posterior_mass)
        q_samples = self._posterior_mass_to_samples(grid, posterior_mass)
        q_samples = F.as_binary_prevalence(q_samples)
        if multiple_confidence_levels:
            region = [
                WithConfidenceABC.construct_region(q_samples, confidence_level=level, method=self.region)
                for level in confidence_level
            ]
        else:
            region = WithConfidenceABC.construct_region(
                q_samples,
                confidence_level=confidence_level,
                method=self.region,
            )
        return F.as_binary_prevalence(q), region


class FiniteSamplePushdownACC(DiscretePushdownACC):
    """
    Exact finite-sample Pushdown-ACC under prior-probability shift.

    This method targets the realized test-sample prevalence J/m, where J is the
    unknown number of positives in the unlabeled sample of size m. Given the
    observed number K of predicted positives, it computes the posterior

        P(J=j | K, D_cal) ∝ P(K | J=j, D_cal) P(J=j)

    on the finite support j in {0, ..., m}. The predictive likelihood integrates
    the independent Beta posteriors over TPR and FPR in closed form:

        K | J=j = BetaBinomial(j, TPR posterior)
                + BetaBinomial(m-j, FPR posterior)

    i.e., a convolution of the positive-class and negative-class predictive
    count distributions. This is the finite-sample counterpart of crisp
    Pushdown-ACC under strict PPS/label-shift assumptions.

    Transfer-radius robustness is intentionally unsupported here because the
    closed-form beta-binomial convolution assumes the calibration and test
    conditional prediction rates are the same.

    The method supports summary modes:
      - mean: exact posterior expected prevalence over the finite support (default)
      - rounded_mean: legacy rounded-to-grid posterior mean
      - mode: finite-grid posterior mode
    """

    SUMMARIES = {"mean", "rounded_mean", "mode"}

    def _check_init_parameters(self):
        super()._check_init_parameters()
        if self.transfer_epsilon > 0:
            raise ValueError(
                f"{self.__class__.__name__} does not support transfer_epsilon > 0; "
                "the finite-sample beta-binomial posterior assumes strict PPS"
            )

    def _discrete_prevalence_posterior(self, classif_predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._beta_params is None:
            raise ValueError("aggregation_fit must be called before computing the finite-sample posterior")

        predicted_positive_count, sample_size = self._predicted_positive_count(classif_predictions)
        if sample_size <= 0:
            raise ValueError("cannot quantify an empty sample")

        grid = np.arange(sample_size + 1, dtype=float) / sample_size
        params: dict = self._beta_params
        log_mass = np.asarray(
            [
                _log_beta_binomial_convolution_pmf(
                    predicted_positive_count=predicted_positive_count,
                    true_positive_count=true_positive_count,
                    sample_size=sample_size,
                    tpr_alpha=params["tpr_alpha"],
                    tpr_beta=params["tpr_beta"],
                    fpr_alpha=params["fpr_alpha"],
                    fpr_beta=params["fpr_beta"],
                )
                for true_positive_count in range(sample_size + 1)
            ],
            dtype=float,
        )

        log_norm = logsumexp(log_mass)
        if not np.isfinite(log_norm):
            raise ValueError("finite-sample posterior has no finite mass")

        posterior_mass = np.exp(log_mass - log_norm)
        return grid, posterior_mass

    def _summarize_discrete_posterior(self, grid: np.ndarray, posterior_mass: np.ndarray) -> float:
        if self.summary == "mean":
            return float(np.sum(grid * posterior_mass))
        if self.summary == "rounded_mean":
            sample_size = len(grid) - 1
            posterior_mean_count = float(np.sum(grid * posterior_mass) * sample_size)
            count = int(np.clip(np.floor(posterior_mean_count + 0.5), 0, sample_size))
            return float(grid[count])
        if self.summary == "mode":
            return float(grid[int(np.argmax(posterior_mass))])
        raise RuntimeError(f"unexpected summary {self.summary}")


class PushdownPACC(AggregativeSoftQuantifier, _PushdownACCBase):
    """
    Uncertainty-propagating PACC for probabilistic classifiers.

    Pushdown-PACC is the soft-output analogue of :class:`PushdownACC`. It
    conditions on the observed mean positive posterior score in the unlabeled
    sample and propagates validation-induced uncertainty in soft TPR/FPR
    pseudo-counts through the PACC inverse.

    Like Pushdown-ACC, this is a continuous calibration-uncertainty posterior
    for a fixed test-sample statistic, not an exact finite-sample posterior over
    the number of positives in the test sample.

    The method supports summary modes:
      - mean: Monte Carlo posterior mean of prevalence (default)
      - mode: histogram mode over Monte Carlo samples
      - plug_in: deterministic transform of posterior means
    """

    def _predicted_positive_prevalence(self, classif_predictions):
        posteriors = np.asarray(classif_predictions, dtype=float)
        if posteriors.ndim != 2 or posteriors.shape[1] < 2:
            raise ValueError(f"{self.__class__.__name__} expects predict_proba outputs with shape (n,2)")
        return float(np.mean(np.clip(posteriors[:, 1], 0.0, 1.0)))

    def aggregation_fit(self, classif_predictions, labels):
        if classif_predictions is None or labels is None:
            raise ValueError(
                f"{self.__class__.__name__} requires validation predictions. "
                "Set val_split to int/float/tuple, or pass validation data explicitly."
            )

        labels = np.asarray(labels)
        posteriors = np.asarray(classif_predictions, dtype=float)
        if posteriors.ndim != 2 or posteriors.shape[1] < 2:
            raise ValueError(f"{self.__class__.__name__} expects predict_proba outputs with shape (n,2)")

        pos = self.classifier.classes_[1]
        pos_mask = labels == pos
        neg_mask = ~pos_mask
        pos_probs = np.clip(posteriors[:, 1], 0.0, 1.0)

        tp = float(np.sum(pos_probs[pos_mask]))
        fn = float(np.sum(1.0 - pos_probs[pos_mask]))
        fp = float(np.sum(pos_probs[neg_mask]))
        tn = float(np.sum(1.0 - pos_probs[neg_mask]))

        self._beta_params = {
            "tpr_alpha": tp + self.beta_prior,
            "tpr_beta": fn + self.beta_prior,
            "fpr_alpha": fp + self.beta_prior,
            "fpr_beta": tn + self.beta_prior,
        }
        return self


class _MarginalIntervals(ConfidenceIntervals):
    """Intervals calculated directly from discrete posterior mass."""

    def __init__(self, estimates):
        self.means_, self.I_low, self.I_high = estimates


class MulticlassFiniteSamplePushdownACC(AggregativeCrispQuantifier, WithConfidenceABC):
    """Finite-sample UP-ACC for hard multiclass predictions.

    Calibration rows have independent symmetric Dirichlet priors with parameter
    prior. Target count compositions have equal prior mass. quantify_conf returns
    the posterior mean and equal-tailed marginal intervals in classifier class
    order. The confidence level applies separately to each class.

    'auto' enumerates small problems and uses streamed informed importance
    sampling otherwise. 'exact' forces enumeration within the allocation
    budget, 'direct' uses four-class convolution, and 'quadrature' uses the
    optional g++ kernel. 'importance' uses n_samples draws, reproducible
    on each call for a fixed integer random_state.
    """

    def __init__(
        self, classifier=None, fit_classifier=True, val_split=5, prior=0.5,
        confidence_level=0.95, backend="auto", n_samples=16384, random_state=0,
    ):
        super().__init__(classifier, fit_classifier, val_split)
        self.prior = prior
        self.confidence_level = confidence_level
        self.backend = backend
        self.n_samples = n_samples
        self.random_state = random_state

    def _check_init_parameters(self):
        if self.fit_classifier and self.val_split is None:
            raise ValueError("Calibration requires a validation split")
        if self.backend not in ("auto", "exact", "direct", "quadrature", "importance"):
            raise ValueError("Unknown inference backend")
        if not np.isfinite(self.prior) or self.prior <= 0:
            raise ValueError("prior must be finite and positive")
        if not isinstance(self.n_samples, (int, np.integer)) or self.n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be in (0, 1)")

    def aggregation_fit(self, classif_predictions, labels):
        self.calibration_ = confusion_matrix(labels, classif_predictions, labels=self.classes_)
        if len(self.classes_) < 2 or self.calibration_.sum() != len(labels):
            raise ValueError("Expected at least two classes and known calibration labels")
        return self

    def aggregate_conf(self, classif_predictions, confidence_level=None):
        from quapy.method import multiclass as mc

        level = self.confidence_level if confidence_level is None else confidence_level
        predictions = np.asarray(classif_predictions)
        if predictions.ndim != 1 or not predictions.size or not np.isin(predictions, self.classes_).all():
            raise ValueError("Expected a nonempty vector of known class labels")
        k = np.array([np.count_nonzero(predictions == label) for label in self.classes_])
        m = len(predictions)
        backend = self.backend
        if backend in ("auto", "exact"):
            feasible = (m + 1) ** (len(k) - 1) <= 2_000_000 and mc.cost(k) <= 2_000_000
            if backend == "exact" and not feasible:
                raise ValueError("Enumeration budget exceeded")
            backend = "exact" if feasible else "importance"
        if backend == "exact":
            estimates = mc.Exact(self.calibration_, m, self.prior).summary(k, confidence_level=level)
        else:
            a = self.calibration_ + self.prior
            if backend == "direct":
                h = mc.direct_convolution(a, k)
            elif backend == "quadrature":
                h = mc.exact_rows(a, k)
            else:
                h, _ = mc.streamed(a, k, self.n_samples, np.random.default_rng(self.random_state))
            estimates = mc.summary(h, confidence_level=level)
        return estimates[0], _MarginalIntervals(estimates)

    def aggregate(self, classif_predictions):
        return self.aggregate_conf(classif_predictions)[0]

    def quantify_conf(self, instances, confidence_level=None):
        return self.aggregate_conf(self.classify(instances), confidence_level)
