"""Imports of optional dependencies, with an error that names the extra."""

import importlib
from types import ModuleType


def import_optional(module: str, extra: str) -> ModuleType:
    """Import a module that comes with one of routetools' optional extras.

    Parameters
    ----------
    module : str
        Dotted name of the module, for example ``"h3.api.basic_int"``.
    extra : str
        Name of the extra that installs it, for example ``"h3"``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ModuleNotFoundError
        If the module is not installed. The message names the extra.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            f"{module} is not installed. It comes with routetools' optional "
            f"'{extra}' extra: install it with `uv sync --extra {extra}`.",
            name=e.name,
        ) from e
