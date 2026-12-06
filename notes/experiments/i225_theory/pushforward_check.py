# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
"""Check the pushforward Stein field of planning.pushforward_warp_stein_field.

For each warp: (1) the divergence it returns against a central finite difference of
phi(x) in x (an independent check of the Liouville term); (2) the pointwise identity
A_pi phi(x) = A_pi~ psi(u) at x = T(u), with grad log pi~ from the warp's own
grad_x_to_grad_u. Targets: Neal's funnel in d = 4 (v ~ N(0, 9), x_i | v ~ N(0, e^v))
with ExponentialScaleWarp(driver 0, gamma 0.5, shifts chosen off zero to exercise them),
and a 3-d shear with two edges.
"""

import numpy as np
from telescopic.control_variates import make_stein_field
from telescopic.planning import pushforward_warp_stein_field

from telescopic.warps import ExponentialScaleWarp, PolynomialShearWarp

rng = np.random.default_rng(2254)


def funnel_grad(x):
    v, rest = x[:, 0], x[:, 1:]
    g = np.empty_like(x)
    g[:, 0] = -v / 9.0 - 0.5 * rest.shape[1] + 0.5 * np.sum(rest**2, axis=1) * np.exp(-v)
    g[:, 1:] = -rest * np.exp(-v)[:, None]
    return g


def shear_grad(x):  # an arbitrary smooth log-density: -|x|^2/2 - 0.1 x0 x1 x2
    g = -x.copy()
    g[:, 0] -= 0.1 * x[:, 1] * x[:, 2]
    g[:, 1] -= 0.1 * x[:, 0] * x[:, 2]
    g[:, 2] -= 0.1 * x[:, 0] * x[:, 1]
    return g


cases = [
    (
        "exponential",
        ExponentialScaleWarp(0, [0.0, 0.5, 0.5, 0.5], shifts=[0.3, 0.1, -0.2, 0.4]),
        funnel_grad,
        4,
    ),
    (
        "shear",
        PolynomialShearWarp(
            {1: {0: (0.7, -0.3)}, 2: {0: (0.2, 0.1), 1: (-0.4, 0.5)}}, shifts=[0.1, -0.2, 0.3]
        ),
        shear_grad,
        3,
    ),
]
for name, warp, grad, d in cases:
    field_u = make_stein_field(np.zeros(d), np.eye(d) * 0.8)
    field_x = pushforward_warp_stein_field(warp, field_u)
    u = rng.standard_normal((20, d)) * 0.8
    x = warp.u_to_x(u)
    phi, div = field_x(x)
    h = 1e-5
    div_fd = np.zeros_like(div)
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        div_fd += (field_x(x + e)[0][:, :, j] - field_x(x - e)[0][:, :, j]) / (2 * h)
    rel_div = np.max(np.abs(div - div_fd)) / np.max(np.abs(div))
    a_x = np.einsum("nqd,nd->nq", phi, grad(x)) + div
    psi, div_psi = field_u(u)
    grad_u = warp.grad_x_to_grad_u(x, grad(x))
    a_u = np.einsum("nqd,nd->nq", psi, grad_u) + div_psi
    rel_id = np.max(np.abs(a_x - a_u)) / np.max(np.abs(a_u))
    print(
        f"{name}: q = {phi.shape[1]}; max relative error of div phi against finite differences {rel_div:.1e}; "
        f"max relative |A_pi phi(x) - A_pi~ psi(u)| {rel_id:.1e}"
    )
