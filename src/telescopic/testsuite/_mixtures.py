"""Gaussian targets and mixtures with exact draws."""

import numpy as np
from scipy.special import logsumexp, ndtr

from telescopic._types import FloatArray, integer, real
from telescopic.testsuite._problem import (
    Problem,
    Reference,
    coordinate_names,
    gaussian_starts,
    moments,
    stan_default,
)


def rotated_gaussian(d: int = 100, *, seed: int = 91) -> Problem:
    """A rotated Gaussian with covariance condition number 10,000.

    Its reference holds the projections on the widest and the narrowest direction.
    """
    d = integer("d", d, minimum=2)
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eigenvalues = np.geomspace(1.0, 1e-4, d)
    cov = (basis * eigenvalues) @ basis.T
    root = basis * np.sqrt(eigenvalues)
    whitening = basis / np.sqrt(eigenvalues)
    extremes = basis[:, [0, -1]]

    def log_prob(x: FloatArray) -> FloatArray:
        return np.asarray(-0.5 * np.sum((x @ whitening) ** 2, axis=-1))

    def grad(x: FloatArray) -> FloatArray:
        return -((x @ whitening) @ whitening.T)

    def draws(n: int, rng: np.random.Generator) -> FloatArray:
        return rng.standard_normal((n, d)) @ root.T

    variance = np.array([1.0, 1e-4])
    names = ["widest direction", "narrowest direction"]
    mean = np.zeros(d)
    return Problem(
        "rotated_gaussian",
        log_prob,
        grad,
        stan_default(d),
        mean,
        cov,
        starts=gaussian_starts(stan_default(d), mean, cov),
        reference={
            "means": Reference(names, lambda x: x @ extremes, np.zeros(2), variance=variance),
            "second moments": Reference(names, lambda x: (x @ extremes) ** 2, variance),
        },
        draws=draws,
    )


def two_modes(d: int = 10, *, separation: float, narrow_scale: float) -> Problem:
    """Two spherical Gaussians with weights 0.7 and 0.3 and scales 1 and ``narrow_scale``."""
    d = integer("d", d, minimum=2)
    separation = real("separation", separation, 0, np.inf)
    narrow_scale = real("narrow_scale", narrow_scale, 0, np.inf)
    weights = np.array([0.7, 0.3])
    scales = np.array([1.0, narrow_scale])
    centers = np.zeros((2, d))
    centers[:, 0] = [-separation / 2, separation / 2]
    normalizers = np.log(weights) - d * np.log(scales)

    def log_components(x: FloatArray) -> FloatArray:
        standardized = (x[..., None, :] - centers) / scales[:, None]
        return np.asarray(normalizers - 0.5 * np.sum(standardized**2, axis=-1))

    def log_prob(x: FloatArray) -> FloatArray:
        return np.asarray(logsumexp(log_components(x), axis=-1))

    def grad(x: FloatArray) -> FloatArray:
        terms = log_components(x)
        responsibilities = np.exp(terms - logsumexp(terms, axis=-1, keepdims=True))
        scores = (centers - x[..., None, :]) / scales[:, None] ** 2
        return np.asarray(np.sum(responsibilities[..., None] * scores, axis=-2))

    def draws(n: int, rng: np.random.Generator) -> FloatArray:
        component = rng.choice(2, size=n, p=weights)
        return np.asarray(
            centers[component] + scales[component, None] * rng.standard_normal((n, d))
        )

    def sides(x: FloatArray) -> FloatArray:
        return np.stack([x[..., 0] < 0, x[..., 0] >= 0], axis=-1).astype(np.float64)

    mean = weights @ centers
    residual = centers - mean
    cov = (weights @ scales**2) * np.eye(d) + (residual.T * weights) @ residual
    left = float(weights @ ndtr(-centers[:, 0] / scales))
    probability = np.array([left, 1 - left])
    return Problem(
        "two_modes",
        log_prob,
        grad,
        stan_default(d),
        mean,
        cov,
        starts=gaussian_starts(stan_default(d), mean, cov),
        reference=moments(mean, np.diag(cov))
        | {
            "probabilities": Reference(
                ["left", "right"], sides, probability, variance=probability * (1 - probability)
            )
        },
        draws=draws,
    )


def four_mode(d: int = 10) -> Problem:
    """A mixture with one mode per quadrant, whose upper right component is curved.

    The curved component scales its second Gaussian coordinate by exp(0.1 * z**2), where z
    is the first centered coordinate. This bends the conditional mean while preserving the
    sign of the second coordinate.
    """
    d = integer("d", d, minimum=2)
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    log_weights = np.log(weights)
    centers = np.zeros((4, d))
    centers[:, :2] = [[-4.0, -4.0], [4.0, -4.0], [-4.0, 4.0], [4.0, 4.0]]
    curvature = np.array([0.0, 0.0, 0.0, 0.1])

    def terms(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        residual = x[..., None, :] - centers
        first = residual[..., 0]
        log_scale = curvature * first**2
        inverse_scale = np.exp(-log_scale)
        latent_second = x[..., 1, None] * inverse_scale
        residual[..., 1] = latent_second - centers[:, 1]
        component = log_weights - log_scale - 0.5 * np.sum(residual**2, axis=-1)
        return component, residual, inverse_scale, latent_second

    def log_prob(x: FloatArray) -> FloatArray:
        component, _, _, _ = terms(x)
        return np.asarray(logsumexp(component, axis=-1))

    def grad(x: FloatArray) -> FloatArray:
        component, residual, inverse_scale, latent_second = terms(x)
        responsibilities = np.exp(component - logsumexp(component, axis=-1, keepdims=True))
        scores = -residual
        scores[..., 0] += 2 * curvature * residual[..., 0] * (residual[..., 1] * latent_second - 1)
        scores[..., 1] *= inverse_scale
        return np.asarray(np.sum(responsibilities[..., None] * scores, axis=-2))

    def draws(n: int, rng: np.random.Generator) -> FloatArray:
        component = rng.choice(4, size=n, p=weights)
        residual = rng.standard_normal((n, d))
        x = centers[component] + residual
        x[:, 1] *= np.exp(curvature[component] * residual[:, 0] ** 2)
        return np.asarray(x)

    # E[exp(a Z**2)] = (1 - 2a)**(-1/2) for a standard normal Z.
    component_means = centers.copy()
    component_means[:, 1] /= np.sqrt(1 - 2 * curvature)
    second_moment = (1 + centers[:, 1] ** 2) / np.sqrt(1 - 4 * curvature)
    second_variance = second_moment - component_means[:, 1] ** 2
    mean = weights @ component_means
    offset = component_means - mean
    cov = np.eye(d) + (offset.T * weights) @ offset
    cov[1, 1] += float(weights @ second_variance) - 1
    # In the order of the components: lower left, lower right, upper left, upper right.
    positive = centers[:, :2] > 0
    signs = np.where(positive, 1, -1)
    probability = np.array([weights @ np.prod(ndtr(centers[:, :2] * s), axis=1) for s in signs])

    def quadrants(x: FloatArray) -> FloatArray:
        inside = (x[..., None, :2] >= 0) == positive
        return np.all(inside, axis=-1).astype(np.float64)

    # Left out: the square of x[1], whose own fourth moment is infinite, as E[exp(0.8 * Z**2)]
    # is, so that its standard errors cannot be trusted.
    steady = np.delete(np.arange(d), 1)
    return Problem(
        "four_mode",
        log_prob,
        grad,
        stan_default(d),
        mean,
        cov,
        starts=gaussian_starts(stan_default(d), mean, cov),
        reference={
            "means": moments(mean, np.diag(cov))["means"],
            "second moments": Reference(
                [coordinate_names(d)[i] for i in steady],
                lambda x: (x[..., steady] - mean[steady]) ** 2,
                np.diag(cov)[steady],
            ),
            "probabilities": Reference(
                ["lower left", "lower right", "upper left", "upper right"],
                quadrants,
                probability,
                variance=probability * (1 - probability),
            ),
        },
        draws=draws,
    )
