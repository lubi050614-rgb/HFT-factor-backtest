"""Lazy optional dependencies and persistent Julia environment."""
import importlib.util
import os
from pathlib import Path

DEFAULT_JULIA_PROJECT = Path.home() / ".hftaf-pysr-julia"
DEFAULT_JULIA_PKG_SERVER = "https://mirrors.nju.edu.cn/julia"


def configure_pysr_env(julia_project=None, pkg_server=None) -> dict[str, str]:
    result = {}
    for key, override, default in (
        ("PYTHON_JULIAPKG_PROJECT", julia_project, DEFAULT_JULIA_PROJECT),
        ("JULIA_PKG_SERVER", pkg_server, DEFAULT_JULIA_PKG_SERVER),
    ):
        if override is not None:
            os.environ[key] = str(override)
        result[key] = os.environ.setdefault(key, str(default))
    return result


def pysr_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("pysr", "sympy"))


def require_pysr():
    configure_pysr_env()
    try:
        import pysr
        import sympy
    except ImportError as exc:
        raise RuntimeError('Install PySR with pip install -e ".[pysr]" or '
                           'uv run --with pysr --with sympy') from exc
    return pysr, sympy
