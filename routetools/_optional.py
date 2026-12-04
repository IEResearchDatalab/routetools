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
        If the module's package is not installed. The message names the extra.
        If the package is installed but one of its own imports is missing, that
        error is raised unchanged.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        # Only a missing ``module`` (or one of its parent packages) means the
        # extra is not installed.
        if e.name is None or not (module == e.name or module.startswith(e.name + ".")):
            raise
        package = module.partition(".")[0]
        raise ModuleNotFoundError(
            f"{package} is not installed. It comes with routetools' optional "
            f"'{extra}' extra: install routetools[{extra}] with pip or, in a "
            f"clone, run `uv sync --extra {extra}` with any other --extra you use.",
            name=e.name,
        ) from e


def import_h3() -> ModuleType:
    """Import h3's integer API, ``h3.api.basic_int``, from the ``h3`` extra.

    Returns
    -------
    ModuleType
        The ``h3.api.basic_int`` module.

    Raises
    ------
    ModuleNotFoundError
        If the optional ``h3`` extra is not installed.
    """
    return import_optional("h3.api.basic_int", extra="h3")
