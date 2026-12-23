# routetools

`routetools` is the open-source implementation and reproduction workflow for
the authors' experiments in the BERS paper. The repository contains the
synthetic benchmarks, CMA-ES and FMS optimization tools, vessel-consumption
models, experiment configurations, validation and interval-certificate
scripts, instructions for obtaining the environmental data, and the scripts
behind the paper's tables and figures. Scores and runtimes reported by other
SWOPP3 participants are external benchmark information, not outputs of this
workflow.

Official website: https://weatherrouting.org/

Official SWOPP3 performance model:
https://github.com/RISE-Maritime/swopp3-performance-model

The RISE Maritime repository is the authoritative source for the SWOPP3
performance model and should be preferred for new benchmark work. The model
implementation retained here supports reproduction of the BERS paper's pinned
experiments.

Data repository in Zenodo: https://zenodo.org/records/23470870

## Structure

The repository is structured into the following directories:

- `routetools/`: installable Python package
- `tests/`: automated tests
- `scripts/`: categorized executable workflows; see [`scripts/README.md`](scripts/README.md)
- `scripts/paper/revision1/` and `scripts/paper/revision2/`: the two Ocean
  Engineering review rounds
- `scripts/paper/reproducibility/synthetic_local_optimality/`: standalone proof
  implementation and documentation; generated routes and certificates are
  recreated locally
- `docs/`: user and paper-reproduction documentation
- `codabench/`: competition package
- `tools/`: development utilities

Large datasets and generated run outputs belong in the ignored `data/` and
`output/` directories; they are not part of the tracked source tree.

Conveniently, a set of workflows via Github Actions are already installed:

- `pre-commit`: run pre-commit hooks
- `pytest`: automatically discover and runs tests in `tests/`

Tools:

- [uv](https://docs.astral.sh/uv/): manage dependencies, Python versions and virtual environments
- [ruff](https://docs.astral.sh/ruff/): lint and format Python code
- [mypy](https://mypy.readthedocs.io/): check types
- [pytest](https://docs.pytest.org/en/): run unit tests
- [pre-commit](https://pre-commit.com/): manage pre-commit hooks
- [prettier](https://prettier.io/): format YAML and Markdown
- [codespell](https://github.com/codespell-project/codespell): check spelling in source code

## Documentation

- [Reproducing the BERS paper](docs/REPRODUCING_BERS_PAPER.md) — complete
  environment, data, experiment, validation, table, and figure workflow.
- [Parametric Performance Model](docs/parametric_model.md) — closed-form RISE model for ship power prediction (hull, wind, wave, and wingsail components).

## Installation

### Application

Install package and pinned dependencies with the [`uv`](https://docs.astral.sh/uv/) package manager:

1. Install `uv`. See instructions for Windows, Linux or MacOS [here](https://docs.astral.sh/uv/getting-started/installation/).

2. Clone the repository:

   ```bash
   git clone https://github.com/IEResearchDatalab/routetools.git
   cd routetools
   ```

3. Install package and dependencies in a virtual environment:

   ```{bash}
   uv sync
   ```

   This installs the cross-platform CPU build of JAX. On a supported Linux
   CUDA host, install the optional GPU runtime explicitly instead:

   ```{bash}
   uv sync --extra cuda
   ```

   The circumnavigation and H3 polygon utilities use a separate optional
   dependency:

   ```{bash}
   uv sync --extra h3
   ```

4. (Optional) Install the SWOPP3 performance model:

   ```{bash}
   uv sync --extra swopp3
   ```

   This installs `swopp3-performance-model` 1.1.0 from RISE Maritime's public
   release, which `tests/test_parametric_model.py` uses as the reference for
   `routetools.performance`. The release has wheels for Linux x86_64 (glibc)
   and Windows x64 only: on macOS and ARM machines the extra installs nothing
   and those tests are skipped, and on musl Linux (e.g. Alpine) it cannot be
   installed.

   `uv sync` keeps only the extras it is given, so list every extra you use,
   for instance `uv sync --extra h3 --extra swopp3`.

5. Run any command or Python script with `uv run`, for instance:

   ```{bash}
   uv run routetools/cmaes.py
   ```

   Alternatively, you can also activate the virtual env and run the scripts normally:

   ```{bash}
   source .venv/bin/activate
   ```

### Library

Install a specific version of the package with `pip` or `uv pip`:

```{bash}
pip install git+https://github.com/IEResearchDatalab/routetools.git
```

The circumnavigation and H3 polygon utilities need the optional `h3` extra:

```{bash}
pip install "routetools[h3] @ git+https://github.com/IEResearchDatalab/routetools.git"
```

### Legacy current-field benchmark data

To be able to run the code, you need to download oceanographic data from [Google Drive](https://drive.google.com/file/d/1jE4adphfGBOWhPETZbNcmh17m6kmOet5/view?usp=sharing). This data is stored in a zip file (15.5 GB) and should be extracted to a folder (24.0 GB).

You can use the following bash script to download the data:

```bash
curl -L -C - \
  -o data.zip \
  'https://drive.usercontent.google.com/download?id=1E52akVR--yPNUHB12vUl2IZH8S9-RuHA&export=download&confirm=t'
unzip -o data.zip -d .
```

The extracted folder should have the following structure:

```
data
├── currents
│   ├── 2023-01-01.nc
│   ├── 2023-01-02.nc
│   ├── ...
│   └── 2023-12-31.nc
├── earth-seas-1km-valid.geo.json
└── earth-seas-2km5-valid.geo.json
```

You can download the data from our Zenodo repository: https://zenodo.org/records/23470870

## Run examples

There are several examples in the `scripts/` folder. You can run them with `uv run`, for instance:

```bash
uv run scripts/experiments/single_run.py
```

If your computer does not have a GPU, you can force JAX to use the CPU with `JAX_PLATFORMS=cpu` before the command. For instance:

```bash
JAX_PLATFORMS=cpu uv run scripts/experiments/single_run.py
```

### ERA5 weather data pipeline

The `routetools.era5` module provides real-world ERA5 wind and wave fields
for weather routing. Two download backends are available:

- **GCS** (default) — Google Cloud archive, no API key required.
- **CDS** — Copernicus Climate Data Store (requires `cdsapi` + API key).

**1. Download ERA5 data** for the Atlantic corridor (USNYC ↔ DEHAM):

```bash
uv run scripts/data/download_era5.py --corridor atlantic --year 2023
```

This creates `data/era5/era5_wind_atlantic_2023.nc` and
`data/era5/era5_waves_atlantic_2023.nc`.

**2. Run the real-world benchmark** (New York → Hamburg, Jan 8 2023):

```bash
uv run scripts/benchmarks/era5_benchmark.py --departure 2023-01-08T00:00:00
```

See `scripts/data/download_era5.py --help` and `scripts/benchmarks/era5_benchmark.py --help`
for all available options.

### SWOPP3 ERA5 pipeline

The default SWOPP3 competition pipeline is:

```bash
uv run scripts/data/download_era5.py
uv run scripts/swopp3/swopp3_run.py
```

These two commands line up without extra path flags. The downloader writes the
four default 2024 files that `scripts/swopp3/swopp3_run.py` expects:

```text
data/era5/era5_wind_atlantic_2024.nc
data/era5/era5_waves_atlantic_2024.nc
data/era5/era5_wind_pacific_2024.nc
data/era5/era5_waves_pacific_2024.nc
```

`scripts/swopp3/swopp3_run.py` validates these files before running any case. If one
or more inputs are missing, it exits immediately with a precise error message
instead of silently substituting a great-circle route or running without
weather data. This is intentional:

- GC cases still require wind and wave data for SWOPP3 energy evaluation.
- Optimised cases require wind data for the CMA-ES vectorfield and wind/wave
  data for the final SWOPP3 energy evaluation.

If you download a different year or only one corridor, pass matching
`--wind-path*` and `--wave-path*` options to `scripts/swopp3/swopp3_run.py`.

### Reproducible SWOPP3 experiment profiles

`scripts/swopp3/swopp3_run.py` supports named experiment profiles stored in
`config.toml`.

Run a named experiment:

```bash
uv run scripts/swopp3/swopp3_run.py k15_p400_w1000
```

Use another TOML file if needed:

```bash
uv run scripts/swopp3/swopp3_run.py k15_p400_w1000 --config-path path/to/experiments.toml
```

Relative paths inside a profile are resolved from the directory that contains
the TOML file, not from your current working directory.

Each profile can define shared defaults plus one or more runs.

The runner writes a resolved manifest to:

```text
output/<experiment>/experiment_manifest.json
```

This records the experiment name, config file, source script, and resolved run
parameters used for the launch.

The CMA-ES seed of each optimised departure is derived from a run-level base
seed, the case and the departure time, so a rerun, a resumed run or a run with
fewer departures repeats the same routes, given the same settings on the same
machine. Set the base seed with `--base-seed` (default 0) or with a
`base_seed` key in a run or in the profile's defaults; the manifest records
each run's value. Three caveats:

- `--resume` does not check the base seed: resume with the value the run
  started with, or the output mixes seeds.
- In a profile run with `dataload_limit` (or `--dataload-limit`) above 0,
  the weather is loaded in batches of months, each with its own time origin,
  so a run with a different limit can give slightly different routes. A run
  without a profile loads each weather file whole and ignores the option.
- GPU runs may not repeat bit for bit, because XLA's GPU reductions are not
  deterministic by default. This has not been tested.

To add a new experiment:

1. Add a new `[swopp3.experiments.<name>]` section to `config.toml`.
2. Put shared parameters under `[swopp3.experiments.<name>.defaults]`.
3. Add one or more `[[swopp3.experiments.<name>.runs]]` entries.
4. Set `source_script` to the script or workflow the profile replaces.
5. Run `uv run scripts/swopp3/swopp3_run.py <name>`.

## Reproduce the results (paper)

The full workflow is documented in
[Reproducing the BERS paper](docs/REPRODUCING_BERS_PAPER.md). It identifies the
exact paper release, environment, archived inputs, experiment and validation
steps, and final table and figure references. Its scope is the authors'
experiments; the multi-participant SWOPP3 comparison remains external.

## Using GPU with JAX

### Quick start (session)

Source the activation script to prefer GPU for JAX in your current shell:

```bash
source scripts/environment/activate_gpu.sh
```

This sets `JAX_PLATFORM_NAME=cuda`, `CUDA_VISIBLE_DEVICES=0`, and `XLA_PYTHON_CLIENT_PREALLOCATE=false` so JAX will pick the local GPU by default.

### Project-wide / tooling

The repository includes a `.env` file with the same defaults; tools that read `.env` (or your CI) can load it. You can also set the variables per-command:

```bash
JAX_PLATFORM_NAME=cuda CUDA_VISIBLE_DEVICES=0 uv run scripts/experiments/single_run.py
```

## Setup development environment (Unix)

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and pre-commit hooks:

```{bash}
make install
```

`uv` will automatically create a virtual environment with the specified Python version in `.python-version` and install the dependencies from `uv.lock` (both standard and dev dependencies). It will also install the package in editable mode.

### Adding new dependencies

Add dependencies with:

```{bash}
uv add <PACKAGE>
```

Add dev dependencies with:

```{bash}
uv add --dev <PACKAGE>
```

Remove dependency with:

```{bash}
uv remove <PACKAGE>
```

In all cases `uv` will automatically update the `uv.lock` file and sync the virtual environment. This can also be done manually with:

```{bash}
uv sync
```

### Create a kernel for Jupyter

```{bash}
uv run ipython kernel install --user --name=routetools
```

### Tools

#### Run pre-commit hooks

Hooks are run on modified files before any commit. To run them manually on all files use:

```{bash}
make hooks
```

#### Run linter and formatter

```{bash}
make ruff
```

#### Run tests

```{bash}
make test
```

#### Run type checker

```{bash}
make mypy
```

## Developer practices (quick guide)

Follow these steps locally before pushing or opening a PR to keep the repository stable and CI-green:

1. Parse the lockfile quickly:

```powershell
python tools/tools_parse_uv_lock.py
```

2. Run pre-commit hooks locally (fast feedback):

```powershell
pre-commit run --all-files
```

3. Run linter and type checks (if you have uv environment):

```powershell
# with uv
uv run ruff check --show-source .
uv run mypy --install-types --non-interactive
# or system-installed tools
ruff check --show-source .
mypy --install-types --non-interactive
```

4. Run the test suite:

```powershell
uv run pytest
```

5. If you need to validate reproducible environment creation, run `uv sync --dev --frozen` on a Linux environment (CI will run this step).

If you are on Windows and the project requires platform-specific packages (for example CUDA-enabled JAX), use WSL2 or a Linux runner for the uv sync step.

### Bypassing pre-commit for small, safe commits

Occasionally you may make a tiny, clearly-safe change (for example: updating a small helper script, fixing a documentation typo, or adding a fallback version file) and want to commit immediately without running the full pre-commit chain locally. In these rare cases you can bypass hooks with:

```powershell
git commit --no-verify -m "chore: small doc or safe fix"
```

Use this sparingly. Always prefer running `pre-commit run --all-files` locally or in your CI workflow. Bypassing hooks should be limited to situations where:

- The change is small and low-risk (docs, generated fallback file).
- You have validated the change manually.
- You plan to run the full checks in CI (or immediately afterwards).

If you are unsure whether a change is safe to commit with `--no-verify`, run the hooks locally first.
