# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
"""Stein identity on Exp(1) restricted to x > 0: boundary term, the bias it causes, and fixes.

For pi(x) = exp(-x) on (0, inf) and a field phi, the divergence theorem gives
  E_pi[A phi] = int_0^inf (pi phi)' dx = [pi phi]_0^inf = -pi(0+) phi(0) = -phi(0)
when pi phi -> 0 at infinity. Checked by quadrature for each column of the package's
default field, then the bias of a control-variate estimate with OLS weights fitted on
independent exact draws, against the prediction -beta . E[Z]. Then three fixes:
(1) multiply each field by x, which vanishes at the boundary; (2) sample u = log x,
pi_u(u) = exp(u - e^u), and use the field in u; (3) detect: the mean of Z over
independent draws, in standard errors.
"""

import numpy as np
from scipy import integrate

from telescopic.control_variates import make_stein_field

rng = np.random.default_rng(2253)
field = make_stein_field([1.0], [[1.0]])  # loc = E[x], cov = Var(x), as a pilot gives


def stein(x, fld=field, grad=lambda x: -np.ones_like(x)):
    phi, div = fld(x[:, None])
    return phi[:, :, 0] * grad(x)[:, None] + div


q = stein(np.ones(1)).shape[1]
quad = np.array(
    [
        integrate.quad(
            lambda t, j=j: np.exp(-t) * stein(np.array([t]))[0, j], 0, np.inf, limit=400
        )[0]
        for j in range(q)
    ]
)
phi0, _ = field(np.zeros((1, 1)))
print(
    f"q = {q}; max |E_pi[A phi_j] - (-phi_j(0))| over columns = {np.max(np.abs(quad + phi0[0, :, 0])):.2e}"
)
print(
    "E_pi[A phi_j] for the first 6 columns (score, linear, erf q50, erf q90, tanh q50, tanh q90):",
    np.round(quad[:6], 4),
)

# OLS weights from independent exact draws, small field {constant, linear}: columns 0, 1.
pilot = rng.exponential(size=4000)
zp = stein(pilot)[:, :2]
zc = zp - zp.mean(0)
beta = np.linalg.lstsq(zc, pilot - pilot.mean(), rcond=None)[0]
draws = rng.exponential(size=(2000, 64))
h = draws.mean(1)
zr = np.array([stein(d)[:, :2].mean(0) for d in draws])
cv = h - zr @ beta
print(
    f"pilot OLS beta on (constant, linear) fields = {np.round(beta, 4)}; "
    f"CV estimate {cv.mean():.4f} +- {cv.std(ddof=1) / np.sqrt(len(cv)):.4f}; "
    f"plain {h.mean():.4f}; predicted bias -beta . E[Z] = {-(beta @ quad[:2]):.4f}"
)


# Fix 1: fields that vanish at the boundary, phi~(x) = x phi(x), divergence phi + x phi'.
def vanishing(x):
    phi, div = field(x)
    return x[:, :, None] * phi, phi[:, :, 0] + x * div


quad1 = np.array(
    [
        integrate.quad(
            lambda t, j=j: np.exp(-t) * stein(np.array([t]), vanishing)[0, j], 0, np.inf, limit=400
        )[0]
        for j in range(q)
    ]
)
print(f"fix 1 (x phi): max |E_pi[A phi~_j]| = {np.max(np.abs(quad1)):.2e}")

# Fix 2: u = log x, pi_u(u) = exp(u - e^u), grad log pi_u = 1 - e^u.
field_u = make_stein_field([-0.5772], [[np.pi**2 / 6]])
quad2 = np.array(
    [
        integrate.quad(
            lambda u, j=j: (
                np.exp(u - np.exp(u))
                * stein(np.array([u]), field_u, lambda u: 1 - np.exp(u))[0, j]
            ),
            -40,
            5,
            limit=400,
        )[0]
        for j in range(q)
    ]
)
print(f"fix 2 (log coordinates): max |E_pi_u[A psi_j]| = {np.max(np.abs(quad2)):.2e}")

# Fix 3: detect, from 4000 independent draws, the column means of Z in standard errors.
zall = stein(pilot)
se = zall.std(0, ddof=1) / np.sqrt(len(pilot))
zscore = np.where(se > 0, zall.mean(0) / np.where(se > 0, se, 1), np.inf * np.sign(zall.mean(0)))
print(
    f"fix 3 (detect): column 0 (constant field) has Z = -1 at every draw (sd 0); "
    f"other columns, |mean / SE|: median {np.median(np.abs(zscore[1:])):.0f}, min {np.min(np.abs(zscore[1:])):.1f}"
)
