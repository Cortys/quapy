"""Importance sampling and marginal summaries for finite target counts.

Rows of a are true classes, columns are predictions. Include the Dirichlet
prior in a before sampling. k contains the observed predicted counts.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln


def acc(p, f):
    """Fit class shares on the simplex, including for rank-deficient channels."""
    c = len(f)

    def objective(q):
        e = q @ p - f
        return e @ e, 2 * p @ e

    res = minimize(
        objective,
        np.ones(c) / c,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * c,
        constraints={"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(c)},
        options={"ftol": 1e-13},
    )
    q = res.x.clip(0)
    q /= q.sum()
    grad = objective(q)[1]
    # The simplex first-order gap certifies the objective even for nonunique fits.
    gap = grad @ q - grad.min()
    if not res.success or not gap < 1e-6:
        raise RuntimeError(f"ACC fit failed ({res.message}, gap={gap})")
    return q


def sample(a, k, n, rng, method="informed"):
    """Draw latent counts and normalized weights using an informed or uniform proposal."""
    if method not in ("uniform", "informed"):
        raise ValueError("Unknown sampling method")
    # Auxiliary population prevalence, integrated out by Exact.
    c, m = len(k), sum(k)
    p = a / a.sum(1, keepdims=True)
    if method == "uniform":
        # DM(1) is flat over compositions for each column.
        t = np.stack([rng.multinomial(int(v), rng.dirichlet(np.ones(c), n)) for v in k], axis=2)
    else:
        q = (1 + m * acc(p, k / m)) / (m + c) if m else np.ones(c) / c
        strength = m * (np.trace(p) / c - 1 / c) ** 2
        b = (c + strength) * q
        z = rng.dirichlet(b, n)
        pred = z @ p
        t = np.stack([rng.multinomial(int(v), z * p[:, j] / pred[:, j, None]) for j, v in enumerate(k)], axis=2)
    x = t.sum(2)
    r = np.arange(m + 1)
    f = gammaln(r + 1)

    def rising(h):
        return gammaln(h + r) - gammaln(h)

    lw = np.zeros(n)
    if method != "uniform":
        lw = np.log(pred) @ k - np.log(z) @ (b - 1)
    for i in range(c):
        lw -= rising(a[i].sum())[x[:, i]]
        if method == "uniform":
            lw += f[x[:, i]]
        for j in range(c):
            v = rising(a[i, j])
            v -= f if method == "uniform" else r * np.log(p[i, j])
            lw += v[t[:, i, j]]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return x, w


def marginal(x, w, m):
    """Accumulate weighted count histograms, one per true class."""
    return np.array([np.bincount(v, w, minlength=m + 1) for v in x.T])


def tails(confidence_level):
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    # Preserve the original discrete quantile thresholds at the default level.
    alpha = 0.025 if confidence_level == 0.95 else (1 - confidence_level) / 2
    return np.array([alpha, 1 - alpha])


def summary(h, bcc=False, confidence_level=0.95):
    """Return mean, lower and upper marginal prevalence limits (three rows)."""
    levels = tails(confidence_level)
    c, m = len(h), h.shape[1] - 1
    r = np.arange(m + 1)
    if not bcc:
        ends = np.array([np.searchsorted(v.cumsum(), levels) for v in h])
        return np.vstack([h @ r, ends.T]) / m
    lo = np.zeros((2, c))
    hi = lo + 1
    for _ in range(24):
        mid = (lo + hi) / 2
        below = (betainc(r + 1, m + c - r - 1, mid[:, :, None]) * h).sum(2) < levels[:, None]
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.vstack([(h @ r + 1) / (m + c), hi])


def sparse_bcc_summary(h):
    # Evaluate only terms with nonzero posterior mass.
    c, m = len(h), h.shape[1] - 1
    i, r = np.nonzero(h)
    w = h[i, r]
    lo = np.zeros((2, c))
    hi = lo + 1
    for _ in range(24):
        mid = (lo + hi) / 2
        v = betainc(r + 1, m + c - r - 1, mid[:, i]) * w
        below = np.array([np.bincount(i, row, minlength=c) for row in v]) < np.array([[0.025], [0.975]])
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.vstack([(h @ np.arange(m + 1) + 1) / (m + c), hi])


def streamed(a, k, n, rng, partial=False):
    """Same informed sampler, with a common weight scale across chunks."""
    m, c = sum(k), len(k)
    p = a / a.sum(1, keepdims=True)
    b = (c + m * (np.trace(p) / c - 1 / c) ** 2) * (1 + m * acc(p, k / m)) / (m + c)
    r = np.arange(m + 1)

    def rise(h):
        return gammaln(h + r) - gammaln(h)

    h = np.zeros((c, m + 1))
    high, total, sq = -np.inf, 0.0, 0.0
    for offset in range(0, n, 64000):
        z = rng.dirichlet(b, min(n - offset, 64000))
        pred = z @ p
        lw = np.log(pred) @ k - np.log(z) @ (b - 1)
        x = np.zeros(z.shape, dtype=int)
        for j, v in enumerate(k):
            t = rng.multinomial(int(v), z * p[:, j] / pred[:, j, None])
            x += t
            for i in range(c):
                lw += (rise(a[i, j]) - r * np.log(p[i, j]))[t[:, i]]
        for i in range(c):
            lw -= rise(a[i].sum())[x[:, i]]
        top = max(high, lw.max())
        scale = np.exp(high - top)
        w = np.exp(lw - top)
        h = h * scale + marginal(x, w, m)
        total, sq, high = total * scale + w.sum(), sq * scale**2 + w @ w, top
    if partial:
        return h, total, sq, high
    return h / total, total**2 / sq
