import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from telescopic import CoupledSampler, sample
from telescopic._autodiff import Differentiated, differentiated
from telescopic.initial import Normal, Uniform
from telescopic.kernels import MALA
from telescopic.target import Target
from telescopic.warnings import InputWarning

INIT = Normal(np.zeros(2), 4 * np.eye(2))
SCALES = np.array([1.0, 2.0])
ADJUSTED = "adjusted by control variates, which divide the standard errors of the means by "
MADE = MALA(1.0, cov=np.eye(2))


@pytest.fixture
def jax():
    # In 64-bit mode for the test alone.
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    yield jax
    jax.config.update("jax_enable_x64", False)


def in_jax(x, scales):
    import jax.numpy as jnp

    return -jnp.sum((x / scales) ** 2, axis=-1) / 2


def in_torch(x, scales):
    import torch

    return -((torch.as_tensor(x) / torch.as_tensor(scales)) ** 2).sum(dim=-1) / 2


# NumPy's, of the tensors that log_prob returns.
@pytest.mark.filterwarnings("ignore:__array__ implementation:DeprecationWarning")
@pytest.mark.parametrize("vectorize", [False, True])
@pytest.mark.parametrize("log_prob", [in_jax, in_torch], ids=["JAX", "torch"])
def test_a_log_density_in_jax_or_torch_gets_its_gradient_unasked(log_prob, vectorize, jax):
    if log_prob is in_torch:
        pytest.importorskip("torch")
    library = "JAX" if log_prob is in_jax else "torch"
    options = {"args": (SCALES,), "vectorize": vectorize, "rng": 0}
    result = sample(log_prob, INIT, 60, **options)
    words = result.configuration
    assert words["gradient"] == (
        f"from {library}; no error found at 8 draws; no jump and no error found along 128 lines "
        "between states of 64 chains after k steps"
    )
    # The means of a Gaussian target are then exact.
    assert words["estimates"].startswith(f"{ADJUSTED}over 1,000;")
    assert result.n_grad > 0  # a kernel with gradients
    # The means of a Gaussian target are then exact, so every gradient that entered was right.
    np.testing.assert_allclose(result.mean().value, 0.0, atol=1e-9)
    off = sample(log_prob, INIT, 5, grad=False, kernel=result.kernel.kernels[1], k=2, **options)
    assert off.configuration["gradient"] == "none, because grad=False"
    assert off.n_grad == 0


def test_every_row_of_a_padded_batch_gets_its_own_gradient(jax):
    for library, log_prob in (("JAX", in_jax), ("torch", in_torch)):
        if library == "torch":
            pytest.importorskip("torch")
        x = np.random.default_rng(1).normal(size=(5, 2))
        values, gradients = Differentiated(library, log_prob, True)(x, SCALES)
        np.testing.assert_allclose(values, -np.sum((x / SCALES) ** 2, axis=1) / 2, rtol=1e-14)
        np.testing.assert_allclose(gradients, -x / SCALES**2, rtol=1e-14)
    # The gradient of float32 code has the accuracy of float32, and says so.
    single = Differentiated("JAX", lambda x: -(x.astype("float32") ** 2).sum(), False)
    assert [part.dtype for part in single(x[0])] == [np.float32, np.float32]


def test_the_64_bit_mode_of_jax_can_be_turned_on_between_two_runs(jax):
    # As after the warning about float32 values, with the same data, for a function compiled
    # before and for a new one.
    jax.config.update("jax_enable_x64", False)
    first = Differentiated("JAX", in_jax, False)
    assert first(np.ones(2), SCALES)[0].dtype == np.float32
    jax.config.update("jax_enable_x64", True)
    for function in (first, Differentiated("JAX", in_jax, False)):
        value, gradient = function(np.array([0.1, 0.2]), SCALES)
        assert value.dtype == np.float64
        np.testing.assert_allclose(gradient, [-0.1, -0.05], rtol=1e-15)


def reasons(log_prob, init=INIT, **options):
    target = Target(log_prob, **options)
    generator = np.random.default_rng(0)
    return differentiated(target, lambda: init.rvs(random_state=generator), False, False)


def test_functions_that_cannot_be_differentiated_run_without_a_gradient(jax):
    jnp = jax.numpy

    def trap(x):  # finite, with a gradient of 0 * inf
        return -(x**2).sum() / 2 + jnp.where(x[0] > 1e3, jnp.sqrt(x[0] - 1e3), 0.0)

    def traced(x):  # another function where JAX traces it
        return -(jnp.asarray(x) ** 2).sum() * (1 if isinstance(x, np.ndarray) else 2)

    def branch(x):
        return jnp.asarray(-np.sum(np.asarray(x) ** 2))

    for log_prob, reason in (
        # JAX could trace the first, but in float32 without its 64-bit mode.
        (lambda x: -(x**2).sum() / 2, "log_prob returns no JAX or torch array"),
        (lambda x: float(-jnp.sum(x**2)), "log_prob returns no JAX or torch array"),
        (trap, "its gradient from JAX is not finite at a draw"),
        (traced, "JAX changes the values of log_prob"),
        (branch, "log_prob could not be differentiated"),
    ):
        assert reasons(log_prob) == (None, reason)
    sampler = CoupledSampler(lambda x: -(x**2).sum() / 2, INIT, rng=0)
    assert not sampler.target.has_grad
    with pytest.raises(ValueError, match="needs the gradient of log_prob") as caught:
        CoupledSampler(branch, INIT, kernel="mala")
    assert caught.value.__notes__ == [
        "the sampler has no gradient, because log_prob could not be differentiated"
    ]


def test_a_gradient_that_is_rarely_not_finite_is_not_taken(jax):
    # NaN above a level that the first 8 draws do not reach, and a later one does.
    draws = np.random.default_rng(0)
    largest = np.sort([INIT.rvs(random_state=draws)[0] for _ in range(64)])
    draws = np.random.default_rng(0)
    level = 0.1 + max(INIT.rvs(random_state=draws)[0] for _ in range(8))
    assert level < largest[-1]

    def rare(x):
        jnp = jax.numpy
        return -(x**2).sum() / 2 + jnp.where(x[0] < level, 0 * jnp.sqrt(level - x[0]), 0.0)

    assert reasons(rare) == (None, "its gradient from JAX is not finite at a draw")


def test_a_later_error_of_an_automatic_gradient_names_the_way_out():
    def failing(x):
        raise RuntimeError("no graph")

    pytest.importorskip("torch")
    with pytest.raises(RuntimeError, match="no graph") as caught:
        Differentiated("torch", failing, False)(np.zeros(2))
    assert "grad=False runs without one" in caught.value.__notes__[0]


def test_jax_is_not_differentiated_for_a_pool_that_may_fork(jax):
    class Unknown:  # another library's
        def submit(self, function, *args, **kwargs):
            raise NotImplementedError

    def why(pool):
        return CoupledSampler(in_jax, INIT, args=(SCALES,), pool=pool, rng=0)._gradient

    context = multiprocessing.get_context
    with (
        ThreadPoolExecutor(1) as threads,
        ProcessPoolExecutor(1, context("spawn")) as spawned,
    ):
        for pool in (None, 2, threads, spawned):
            assert why(pool) == ("JAX", "")
    pools = [Unknown()]
    if "fork" in multiprocessing.get_all_start_methods():  # Windows has none
        fork = context("fork")
        # The second is as a multiprocessing pool, whose workers start when it is made.
        pools += [ProcessPoolExecutor(1, fork), SimpleNamespace(map=map, _ctx=fork)]
    for pool in pools:
        source, reason = why(pool)
        assert (source, "may be forks of this process" in reason) == ("", True)


def test_progress_announces_the_compilation(jax, capsys):
    options = {"args": (SCALES,), "rng": 0}
    CoupledSampler(in_jax, INIT, **options)
    assert not capsys.readouterr().err
    CoupledSampler(in_jax, INIT, progress=True, **options)
    assert capsys.readouterr().err == "telescopic: JAX compiles the gradient of log_prob\n"


def test_a_torch_function_is_differentiated_only_where_its_graph_reaches_x():
    torch = pytest.importorskip("torch")

    def supported(x):  # a constant outside the support, without a graph
        x = torch.as_tensor(x)
        return -x.sum() if bool((x > 0).all()) else torch.tensor(-torch.inf)

    def number(x):  # a number outside it
        return -torch.as_tensor(x).sum() if (x > 0).all() else -np.inf

    detached = reasons(lambda x: -(torch.as_tensor(x).detach() ** 2).sum())
    assert detached == (None, "log_prob could not be differentiated")
    for log_prob in (supported, number):
        function, words = reasons(log_prob)
        assert (function.library, words) == ("torch", "")
        value, gradient = function(np.array([1.0, -1.0]))
        assert (value, gradient.tolist()) == (-np.inf, [0.0, 0.0])
    everywhere = lambda x: -np.inf
    assert reasons(everywhere) == (None, "log_prob returns no JAX or torch array")


def test_a_finite_number_from_a_torch_function_has_no_gradient():
    # Its dependence on x is lost, so a gradient of 0 would be wrong.
    torch = pytest.importorskip("torch")

    def lost(x):
        value = -(torch.as_tensor(x) ** 2).sum() / 2
        return value if x[0] > 0 else float(value)

    assert reasons(lost) == (None, "its gradient from torch is not finite at a draw")
    _, gradient = Differentiated("torch", lost, False)(np.array([-1.0, 1.0]))
    assert np.isnan(gradient).all()


def test_the_checks_catch_a_gradient_that_the_code_changes(jax):
    def stopped(x):
        return -jax.numpy.sum(x**2) / 2 - jax.lax.stop_gradient(jax.numpy.sum(x**2)) / 100

    with pytest.warns(InputWarning, match="the gradient from JAX disagrees .* grad=False runs"):
        result = sample(stopped, INIT, 40, kernel=MADE, k=10, rng=0)
    words = result.configuration
    assert words["gradient"].startswith("from JAX; an error found at 8 of 8 draws; a jump or")
    assert words["estimates"].startswith("plain averages")
    np.testing.assert_array_equal(
        result.mean().replicates, result.mean(control_variates=False).replicates
    )


def test_a_passed_gradient_is_used_as_it_is(jax):
    # In a process that has JAX, for a function that it could differentiate.
    def grad(x, scales):
        return -np.asarray(x) / scales**2

    result = sample(in_jax, INIT, 5, grad=grad, args=(SCALES,), kernel=MADE, k=40, rng=0)
    assert result.configuration["gradient"].startswith("passed as grad;")
    with pytest.raises(ValueError, match="leave out log_prob_and_grad"):
        CoupledSampler(in_jax, INIT, grad=False, log_prob_and_grad=grad)
    with pytest.raises(TypeError, match="grad must be callable or None, not bool"):
        CoupledSampler(in_jax, INIT, grad=True)


def test_draws_outside_the_bounds_are_not_differentiated(jax):
    def beta(x):
        return jax.numpy.sum(jax.numpy.log(x) + jax.numpy.log1p(-x))

    wide = Uniform(-np.ones(2), 2 * np.ones(2))
    sampler = CoupledSampler(beta, wide, lower=0, upper=1, rng=0)
    assert sampler.target.has_grad


def test_an_automatic_gradient_is_pickled_after_its_compilation(jax):
    function = Differentiated("JAX", in_jax, True)
    x = np.ones((3, 2))
    expected = function(x, SCALES)
    copy = pickle.loads(pickle.dumps(function))
    for a, b in zip(copy(x, SCALES), expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_gradient_that_is_not_finite_at_a_start_names_the_way_out(jax):
    # Finite at the draws of the detection, as a rare start would find it.
    function = Differentiated("JAX", lambda x: jax.numpy.sqrt(x[0]), False)
    target = Target(lambda x: 0.0, log_prob_and_grad=function)
    with pytest.raises(ValueError, match=r"JAX returned .* there; pass grad=False to run"):
        target.log_prob_and_grad(np.zeros((1, 1)), start=True)


def test_the_workers_of_a_pool_compile_the_gradient_again_in_the_mode_of_this_process(jax):
    options = {"args": (SCALES,), "kernel": MADE, "k": 40, "rng": 0}
    alone, pooled = (sample(in_jax, INIT, 8, pool=pool, **options) for pool in (None, 2))
    assert pooled.configuration["gradient"].startswith("from JAX;")
    np.testing.assert_array_equal(pooled.meeting_times, alone.meeting_times)
    # The proposals follow the gradient, which float32 would round.
    np.testing.assert_array_equal(pooled.measure.atoms, alone.measure.atoms)
