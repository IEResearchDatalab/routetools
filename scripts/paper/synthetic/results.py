import gc
import json
import os
from pathlib import Path
from typing import Any

import jax
import pandas as pd
import typer

from routetools.cmaes import optimize
from routetools.config import list_config_combinations
from routetools.fms import optimize_fms
from routetools.land import Land

# A valid cost is finite, non-negative and below 1e4, far under any land penalty
MAX_VALID_COST = 1e4
# The statuses of run_status, in the order build_dataframe reports them
STATUSES = ("ok", "src_dst_on_land", "cmaes_on_land", "fms_worse")


def _is_valid_cost(cost: float | None) -> bool:
    return cost is not None and 0 <= cost < MAX_VALID_COST


def run_status(record: dict[str, Any]) -> str:
    """Classify one run from the JSON record that run_param_configuration wrote.

    Returns
    -------
    str
        ``"src_dst_on_land"`` when the source or destination is on land and
        nothing ran; ``"cmaes_on_land"`` when the CMA-ES route crossed land
        (or its cost is negative or a land penalty); ``"fms_worse"`` when FMS
        ended above CMA-ES (or its cost is invalid); ``"ok"`` otherwise.
    """
    if "cost_cmaes" not in record:
        return "src_dst_on_land"
    if not _is_valid_cost(record["cost_cmaes"]):
        return "cmaes_on_land"
    if not _is_valid_cost(record.get("cost_fms")):
        return "fms_worse"
    return "ok"


def run_param_configuration(
    params: dict, path_jsons: str = "json", idx: int = 0, verbose: bool = False
) -> None:
    """Run the optimization algorithm with the given parameters.

    Parameters
    ----------
    params : dict
        Dictionary with the parameters
    path_jsons : str, optional
        Path to the folder where the JSON files will be saved, by default "json"
    idx : int, optional
        JSON number, by default 0
    """
    # Path to the JSON file
    path_json = f"{path_jsons}/{idx:06d}.json"
    # If the file already exists, skip
    if os.path.exists(path_json):
        return

    # Initialize the results dictionary with the parameters
    results = {**params}
    # src and dst are jnp arrays, convert them to lists
    results["src"] = params["src"].tolist()
    results["dst"] = params["dst"].tolist()

    # Load the vectorfield function
    vfname = params["vectorfield"]
    vectorfield_module = __import__(
        "routetools.vectorfield", fromlist=["vectorfield_" + vfname]
    )
    vectorfield = getattr(vectorfield_module, "vectorfield_" + vfname)

    # Load the land
    land = Land(
        params["xlim"],
        params["ylim"],
        water_level=params["water_level"],
        resolution=params.get("resolution", 1),
        random_seed=params.get("random_seed", 0),
        outbounds_is_land=params["outbounds_is_land"],
    )

    # Check if the land is valid
    if land(params["src"]) or land(params["dst"]):
        print(f"{idx}: Source or destination is on land.")
        # Save the results in a JSON file
        with open(path_json, "w") as f:
            json.dump(results, f, indent=4)
        return

    # CMA-ES optimization algorithm
    curve, dict_cmaes = optimize(
        vectorfield,
        params["src"],
        params["dst"],
        land=land,
        penalty=params["penalty"],
        travel_stw=params.get("travel_stw"),
        travel_time=params.get("travel_time"),
        K=params["K"],
        L=params["L"],
        num_pieces=params.get("num_pieces", 1),
        popsize=params["popsize"],
        sigma0=params["sigma0"],
        tolfun=params["tolfun"],
        damping=params["damping"],
        maxfevals=params["maxfevals"],
        weight_l1=params.get("weight_l1", 1.0),
        weight_l2=params.get("weight_l2", 0.0),
        seed=params.get("cmaes_seed", 0),
        verbose=verbose,
    )
    cost_cmaes = dict_cmaes["cost"]

    # Update the results dictionary with the optimization results
    results.update(
        {
            "cost_cmaes": cost_cmaes,
            "comp_time_cmaes": dict_cmaes["comp_time"],
            "compile_time_cmaes": dict_cmaes["compile_time"],
            "run_time_cmaes": dict_cmaes["run_time"],
            "niter_cmaes": dict_cmaes["niter"],
            "curve_cmaes": curve.tolist(),
        }
    )

    # Check if the route crosses land
    if land(curve).any() or cost_cmaes < 0:
        print(f"{idx}: CMA-ES solution crosses land.")
        # Store NaN as cost
        results["cost_cmaes"] = float("nan")
        # Save the results in a JSON file
        with open(path_json, "w") as f:
            json.dump(results, f, indent=4)
        # Stop here, no need to run FMS
        return

    # FMS variational algorithm (refinement)
    curve_fms, dict_fms = optimize_fms(
        vectorfield,
        curve=curve,
        land=land,
        travel_stw=params.get("travel_stw"),
        travel_time=params.get("travel_time"),
        patience=params["refiner_patience"],
        damping=params["refiner_damping"],
        maxfevals=params["refiner_maxfevals"],
        weight_l1=params.get("weight_l1", 1.0),
        weight_l2=params.get("weight_l2", 0.0),
        verbose=verbose,
    )
    # FMS returns an extra dimension, we ignore that
    curve_fms = curve_fms[0]
    cost_fms = dict_fms["cost"][0]

    if round(cost_fms, 3) > round(cost_cmaes, 3):
        # The FMS went wrong
        cost_fms = float("nan")

    # Update the results dictionary with the optimization results
    results.update(
        {
            "cost_fms": cost_fms,  # FMS returns a list of costs
            "comp_time_fms": dict_fms["comp_time"],
            "compile_time_fms": dict_fms["compile_time"],
            "run_time_fms": dict_fms["run_time"],
            "niter_fms": dict_fms["niter"],
            "curve_fms": curve_fms.tolist(),
        }
    )

    # Save the results in a JSON file
    with open(path_json, "w") as f:
        json.dump(results, f, indent=4)

    # Delete the results variable to free up memory
    results.clear()
    del results
    # Force garbage collection to free up memory
    # This is important to avoid memory leaks
    gc.collect()
    # Clear the cache to free up memory
    jax.clear_caches()


def build_dataframe(
    path_jsons: str = "json",
    path_results: str | None = None,
    experiment: str = "noland",
) -> pd.DataFrame:
    """Build a dataframe with the results.

    Every run gets a ``status`` (see :func:`run_status`). All runs, failed ones
    included, are written to ``runs_<experiment>.csv`` and counted on stdout.
    The returned dataframe and ``results_<experiment>.csv`` hold the
    successful runs only (``status == "ok"``), as the tables expect.

    Parameters
    ----------
    path_jsons : str, optional
        Path to the folder where the JSON files are stored, by default "json"
    path_results : str, optional
        Path to the output folder, by default None
    experiment : str, optional
        Experiment name used in the CSV file names, by default "noland"

    Returns
    -------
    pd.DataFrame
        Dataframe with the successful runs

    Raises
    ------
    ValueError
        If runs with the same land configuration disagree on whether the
        source or destination is on land, or if no run succeeded.
    """
    # Read the results as dictionaries and store them in a list
    ls_files = os.listdir(path_jsons)
    ls_results = []
    for file in ls_files:
        with open(f"{path_jsons}/{file}") as f:
            d: dict[str, Any] = json.load(f)
            # Drop curves
            d.pop("curve_cmaes", None)
            d.pop("curve_fms", None)
            # Add the json file number
            d["json"] = int(file.split(".")[0])
            d["status"] = run_status(d)
            ls_results.append(d)

    if not ls_results:
        raise ValueError(
            f"{experiment}: no successful runs: no records in {path_jsons}"
        )

    # Build the dataframe of all runs, failed ones included
    df = pd.DataFrame(ls_results)
    df_runs = df.sort_values("json", ignore_index=True)

    # Record every run and report the failures, before the checks below can
    # stop the aggregation
    counts = df_runs["status"].value_counts()
    summary = f"{len(df_runs)} runs; " + ", ".join(
        f"{status} {counts.get(status, 0)}" for status in STATUSES
    )
    print(f"{experiment}: {summary}")
    if path_results:
        df_runs.to_csv(
            path_results + f"/runs_{experiment}.csv",
            index=False,
            float_format="%.6f",
        )

    # Land generation check: under the same conditions, the land should be the
    # same, so the source or destination is on land in all the runs of a land
    # configuration or in none. Check every run, before any filtering; runs
    # without land have no resolution or random_seed (NaN), so keep NaN keys.
    col_land = ["vectorfield", "water_level", "resolution", "random_seed"]
    col_land = [col for col in col_land if col in df_runs.columns]
    is_src_dst_on_land = df_runs["status"] == "src_dst_on_land"
    df_group = is_src_dst_on_land.groupby(
        [df_runs[col] for col in col_land], dropna=False
    ).mean()
    mask_wrong = ~((df_group == 0) | (df_group == 1))
    if mask_wrong.any():
        keys = [k if isinstance(k, tuple) else (k,) for k in df_group[mask_wrong].index]
        wrong = ", ".join(str(dict(zip(col_land, k, strict=True))) for k in keys)
        raise ValueError(f"Land generation is not consistent: {wrong}")

    # The results tables use the successful runs only: their costs are valid
    # (run_status), so no NaN, negative or land-penalty cost is left
    if counts.get("ok", 0) == 0:
        raise ValueError(
            f"{experiment}: no successful runs in {path_jsons} ({summary})"
        )
    df = df[df["status"] == "ok"].drop(columns="status")

    # We need to fill NaNs in resolution and random_seed with -1
    # so we can group by them
    for col in col_land:
        df[col] = df[col].fillna(-1)

    # --------------------------------------------------------
    # EXTRA COLUMNS
    # --------------------------------------------------------

    # Total computation time
    df["comp_time"] = df["comp_time_cmaes"] + df["comp_time_fms"]
    # Its compilation and the rest; the tables and figures use comp_time
    for part in ("compile_time", "run_time"):
        if f"{part}_cmaes" in df.columns and f"{part}_fms" in df.columns:
            df[part] = df[f"{part}_cmaes"] + df[f"{part}_fms"]

    # FMS gains w.r.t. CMA-ES
    df["gain_fms"] = 100 * ((df["cost_cmaes"] - df["cost_fms"]) / df["cost_cmaes"])

    # Group by "water_level", "resolution" and "random_seed"
    # Get the lowest "cost_fms" for each group
    df_best = df.sort_values("cost_fms").groupby(col_land).first().reset_index()
    # Add that best cost to the original dataframe
    df_best = df_best.rename(columns={"cost_fms": "cost_best"})
    df = df.merge(
        df_best[col_land + ["cost_best"]],
        on=col_land,
        how="left",
    )

    # Compare CMAES cost with best (percentage error)
    df["percterr_cmaes"] = 100 * (df["cost_cmaes"] / df["cost_best"] - 1)
    df["percterr_fms"] = 100 * (df["cost_fms"] / df["cost_best"] - 1)

    # If the percentage error < 0.1% we assume the best solution was found
    df["isoptimal_cmaes"] = df["percterr_cmaes"] <= 0.1
    df["isoptimal_fms"] = df["percterr_fms"] <= 0.1

    if path_results:
        df.to_csv(
            path_results + f"/results_{experiment}.csv",
            index=False,
            float_format="%.6f",
        )
    return df


def main(
    experiment: str = "noland",
    path_results: str = "output",
    path_config: str | None = None,
    verbose: bool = False,
):
    """Run the results.

    Parameters
    ----------
    experiment : str, optional
        Name of the experiment, by default "noland"
    path_results : str, optional
        Path to the output folder, by default "output"
    path_config : str, optional
        Explicit configuration path. By default, load ``config_<experiment>.toml``
        from this script's directory.
    """
    config_path = (
        Path(path_config)
        if path_config is not None
        else Path(__file__).resolve().with_name(f"config_{experiment}.toml")
    )
    if not config_path.is_file():
        raise FileNotFoundError(f"Synthetic experiment config not found: {config_path}")

    # Generate the list of parameters
    ls_params = list_config_combinations(str(config_path))

    # Ensure the output folder exists
    os.makedirs(path_results, exist_ok=True)
    path_jsons = path_results + "/" + experiment
    os.makedirs(path_jsons, exist_ok=True)

    # We cannot multiprocess with JAX, because JAX uses a threadpool
    for idx, params in enumerate(ls_params):
        run_param_configuration(params, path_jsons, idx, verbose=verbose)

    # Build the dataframe once at the end
    build_dataframe(path_jsons, path_results=path_results, experiment=experiment)


if __name__ == "__main__":
    typer.run(main)
