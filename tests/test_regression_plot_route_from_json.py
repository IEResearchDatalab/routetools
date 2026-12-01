"""``plot_route_from_json`` must plot the JSON that the synthetic runner writes.

``scripts/paper/synthetic/results.py`` saves the refined route as
``curve_fms``, but ``plot_route_from_json`` read ``curve_b``, so
``scripts/paper/synthetic/figures.py`` (the route figures) stopped with
``KeyError: 'curve_b'``.
"""

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from routetools.config import list_config_combinations
from routetools.plot import plot_route_from_json

SYNTHETIC = Path(__file__).resolve().parents[1] / "scripts" / "paper" / "synthetic"


def _load_results_script():
    spec = importlib.util.spec_from_file_location(
        "synthetic_results", SYNTHETIC / "results.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plot_route_from_json_plots_the_runner_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep pycma's output files out of the repo
    results = _load_results_script()
    # The runner clears JAX's caches after each run; spare the rest of the suite.
    monkeypatch.setattr(results.jax, "clear_caches", lambda: None)
    params = next(
        p
        for p in list_config_combinations(str(SYNTHETIC / "config_noland.toml"))
        if p["vectorfield"] == "fourvortices"
    )
    # Paper keys with a tiny budget, a fixed nonzero seed, so the run repeats
    # exactly, and a float penalty, which every version of the land penalty
    # accepts.
    params.update(
        popsize=8,
        L=32,
        K=4,
        maxfevals=80,
        refiner_maxfevals=20,
        penalty=1e10,
        cmaes_seed=1,
    )
    results.run_param_configuration(params, str(tmp_path), idx=0)
    path = tmp_path / "000000.json"
    data = json.loads(path.read_text())

    fig, ax = plot_route_from_json(str(path))
    try:
        lines = {line.get_label().split(" ")[0]: line for line in ax.get_lines()}
        for name, curve, cost in (
            ("CMA-ES", "curve_cmaes", "cost_cmaes"),
            ("BERS", "curve_fms", "cost_fms"),
        ):
            xy = np.column_stack(lines[name].get_data())
            np.testing.assert_allclose(xy, np.asarray(data[curve]), rtol=1e-6)
            assert lines[name].get_label().endswith(f" = {data[cost]:.3f})")
    finally:
        plt.close(fig)
