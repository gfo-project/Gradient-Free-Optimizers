"""Test that optimum='minimum' minimizes and reports original-unit scores."""

import concurrent.futures
import math

import numpy as np

from gradient_free_optimizers import (
    DownhillSimplexOptimizer,
    HillClimbingOptimizer,
    RandomSearchOptimizer,
)
from gradient_free_optimizers._distributed import BaseDistribution


class _LocalDistributed(BaseDistribution):
    def __init__(self, n_workers=2, is_async=False):
        super().__init__(n_workers)
        self._is_async = is_async
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)

    def _distribute(self, func, params_batch):
        futures = [self._pool.submit(func, p) for p in params_batch]
        return [f.result() for f in futures]

    def _submit(self, func, params):
        return self._pool.submit(func, params)

    def _wait_any(self, futures):
        done, _ = concurrent.futures.wait(futures, return_when="FIRST_COMPLETED")
        completed = next(iter(done))
        return completed, completed.result()


search_space = {"x0": np.arange(-5, 6, 1)}


def sphere(params):
    return params["x0"] ** 2


def shifted_parabola(params):
    return params["x"] ** 2 + 1.0


def test_optimum_minimum_finds_low_score():
    """With optimum='minimum', best_score should be near 0, not 25."""
    opt = HillClimbingOptimizer(search_space, random_state=0)
    opt.search(sphere, n_iter=30, optimum="minimum", verbosity=False)

    assert 0 <= opt.best_score < 5, (
        f"optimum='minimum' should minimize, but best_score={opt.best_score} "
        f"with best_para={opt.best_para} (expected score near 0 at x0=0)"
    )


def test_optimum_minimum_best_score_and_search_data_original_units():
    """best_score and search_data['score'] must be in original (non-negated) units."""
    opt = HillClimbingOptimizer({"x": (-5.0, 5.0)}, random_state=0)
    opt.search(shifted_parabola, n_iter=50, optimum="minimum", verbosity=False)

    expected_best = shifted_parabola(opt.best_para)
    assert opt.best_score >= 1.0
    assert math.isclose(opt.best_score, expected_best)

    df = opt.search_data
    assert math.isclose(opt.best_score, df["score"].min())
    for _, row in df.iterrows():
        assert math.isclose(row["score"], row["x"] ** 2 + 1.0)


def test_optimum_minimum_callbacks_original_units():
    """CallbackInfo fields score, best_score, and convergence use original units."""
    infos = []

    opt = HillClimbingOptimizer({"x": (-5.0, 5.0)}, random_state=0)
    opt.search(
        shifted_parabola,
        n_iter=20,
        optimum="minimum",
        verbosity=False,
        callbacks=[infos.append],
    )

    assert len(infos) == 20
    running_min = math.inf
    for info in infos:
        expected = shifted_parabola(info.params)
        running_min = min(running_min, expected)
        assert math.isclose(info.score, expected)
        assert math.isclose(info.best_score, running_min)
        assert math.isclose(info.convergence[-1], running_min)

    for i in range(1, len(infos)):
        assert infos[i].best_score <= infos[i - 1].best_score


def test_optimum_minimum_max_score_stops_early():
    """max_score refers to original-unit score when optimum='minimum'."""
    opt = HillClimbingOptimizer({"x": (-5.0, 5.0)}, random_state=0)
    opt.search(
        shifted_parabola,
        n_iter=100,
        max_score=1.5,
        optimum="minimum",
        verbosity=False,
    )

    assert len(opt.search_data) < 100
    assert opt.best_score <= 1.5


def test_optimum_minimum_memory_warm_start():
    """memory_warm_start from a minimization search_data preserves original units."""
    opt1 = HillClimbingOptimizer({"x": np.linspace(-5, 5, 21)}, random_state=0)
    opt1.search(shifted_parabola, n_iter=15, optimum="minimum", verbosity=False)

    opt2 = HillClimbingOptimizer({"x": np.linspace(-5, 5, 21)}, random_state=1)
    opt2.search(
        shifted_parabola,
        n_iter=15,
        optimum="minimum",
        memory_warm_start=opt1.search_data,
        verbosity=False,
    )

    assert opt2.best_score >= 1.0
    assert math.isclose(opt2.best_score, shifted_parabola(opt2.best_para))
    for _, row in opt2.search_data.iterrows():
        assert math.isclose(row["score"], row["x"] ** 2 + 1.0)


def test_optimum_minimum_print_summary(capsys):
    """print_summary displays original-unit best_score and statistics."""
    opt = HillClimbingOptimizer({"x": (-5.0, 5.0)}, random_state=0)
    opt.search(
        shifted_parabola,
        n_iter=20,
        optimum="minimum",
        verbosity=["print_results", "print_statistics"],
    )
    out = capsys.readouterr().out
    assert str(opt.best_score) in out
    assert opt._data.score_min >= 1.0
    assert opt._data.score_max >= opt._data.score_min


def test_optimum_minimum_distributed_original_units():
    """Distributed search modes with optimum='minimum' report original-unit scores."""
    for opt_cls, is_async in [
        (HillClimbingOptimizer, False),
        (HillClimbingOptimizer, True),
        (DownhillSimplexOptimizer, True),
    ]:
        distributed = _LocalDistributed(n_workers=2, is_async=is_async).distribute(
            shifted_parabola
        )
        opt = opt_cls({"x": (-5.0, 5.0)}, random_state=0)
        opt.search(distributed, n_iter=20, optimum="minimum", verbosity=False)

        assert opt.best_score >= 1.0
        assert math.isclose(opt.best_score, shifted_parabola(opt.best_para))
        assert math.isclose(opt.best_score, opt.search_data["score"].min())


def test_optimum_minimum_catch_fallback_original_units():
    """Catch fallback scores remain in original units in search_data."""

    def flaky(params):
        if params["x"] > 2.0:
            raise ValueError("out of range")
        return params["x"] ** 2 + 1.0

    opt = RandomSearchOptimizer({"x": np.linspace(-3, 5, 9)}, random_state=0)
    opt.search(
        flaky,
        n_iter=20,
        optimum="minimum",
        catch={ValueError: 1e6},
        verbosity=False,
    )

    df = opt.search_data
    assert 1e6 in df["score"].values
    assert -1e6 not in df["score"].values
    assert 1.0 <= opt.best_score < 1e6
    assert math.isclose(opt.best_score, df["score"].min())


def test_optimum_minimum_early_stopping():
    """early_stopping works with original-unit scores when optimum='minimum'."""
    opt = HillClimbingOptimizer({"x": np.array([2.0])}, random_state=0)
    opt.search(
        shifted_parabola,
        n_iter=50,
        early_stopping={"n_iter_no_change": 5, "tol_rel": 1.0},
        optimum="minimum",
        verbosity=False,
    )

    assert len(opt.search_data) < 50
    assert math.isclose(opt.best_score, 5.0)


def test_optimum_minimum_ignores_inf_and_nan():
    """Invalid inf/nan evaluations do not corrupt best_score, callbacks, or stopping."""
    seq = iter([float("nan"), float("-inf"), float("inf"), 10.0, 8.0, 6.0, 4.0, 2.0])
    infos = []

    opt = RandomSearchOptimizer({"x": np.linspace(0, 10, 11)}, random_state=0)
    opt.search(
        lambda _: next(seq),
        n_iter=8,
        memory=False,
        optimum="minimum",
        max_score=1.0,
        early_stopping={"n_iter_no_change": 3},
        verbosity=False,
        callbacks=[infos.append],
    )

    assert len(infos) == 8
    assert math.isclose(opt.best_score, 2.0)
    assert math.isclose(infos[-1].best_score, 2.0)
    assert math.isclose(infos[-1].convergence[-1], 2.0)
