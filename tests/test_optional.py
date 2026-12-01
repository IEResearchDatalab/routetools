"""Tests for routetools._optional, the imports of optional extras."""

import sys

import pytest

from routetools._optional import import_optional


def test_missing_package_names_the_extra():
    with pytest.raises(ModuleNotFoundError) as info:
        import_optional("routetools_test_missing_pkg.api", extra="demo")
    message = str(info.value)
    assert message.startswith("routetools_test_missing_pkg is not installed")
    assert "'demo' extra" in message
    assert "routetools[demo]" in message
    assert "uv sync --extra demo" in message
    assert info.value.name == "routetools_test_missing_pkg"


def test_missing_dependency_of_installed_package_is_not_relabelled(
    tmp_path, monkeypatch
):
    """An installed package whose own import fails is not reported as missing."""
    package = tmp_path / "routetools_test_broken_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("import routetools_test_missing_dep\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "routetools_test_broken_pkg", raising=False)

    with pytest.raises(ModuleNotFoundError) as info:
        import_optional("routetools_test_broken_pkg", extra="demo")
    assert info.value.name == "routetools_test_missing_dep"
    assert "extra" not in str(info.value)


def test_installed_module_is_returned():
    import json

    assert import_optional("json", extra="demo") is json
