"""Version numbers are written in several files; keep them identical."""

import re
import tomllib
from pathlib import Path

import pytest

import temporal_networks

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("filename, pattern", [
    ("pyproject.toml", None),
    ("README.md", r"note\s+= \{Version ([^}]+)\}"),
    ("docs/index.rst", r"note\s+= \{Version ([^}]+)\}"),
    ("CITATION.cff", r"(?m)^version: (\S+)$"),
])
def test_version_is_consistent(filename, pattern):
    text = (ROOT / filename).read_text(encoding="utf-8")
    if pattern is None:
        version = tomllib.loads(text)["project"]["version"]
    else:
        version = re.search(pattern, text).group(1)
    assert version == temporal_networks.__version__


def test_every_public_function_is_documented_with_an_example():
    api = (ROOT / "docs" / "api.rst").read_text(encoding="utf-8")
    for name in temporal_networks.__all__:
        assert ">>>" in getattr(temporal_networks, name).__doc__, name
        assert f".. autofunction:: {name}\n" in api + "\n", name
