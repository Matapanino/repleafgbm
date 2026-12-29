"""What split_backend="auto" does when the Rust package is missing or broken."""

import sys
import warnings

import pytest

from repleafgbm.backends import NumPySplitBackend, make_split_backend


def test_auto_warns_when_the_installed_extension_cannot_be_loaded(tmp_path, monkeypatch):
    package = tmp_path / "repleafgbm_native"
    package.mkdir()
    (package / "__init__.py").write_text('raise ImportError("dlopen: bad file")')
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "repleafgbm_native", raising=False)
    with pytest.warns(RuntimeWarning, match="cannot be loaded.*dlopen: bad file"):
        assert isinstance(make_split_backend("auto"), NumPySplitBackend)


def test_auto_is_silent_when_the_extension_is_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "repleafgbm_native", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(make_split_backend("auto"), NumPySplitBackend)
