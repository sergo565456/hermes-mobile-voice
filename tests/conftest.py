"""Load the plugin as a package. Hermes modules are stubbed per test."""

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_plugin():
    if "hermes_mobile_voice" in sys.modules:
        return sys.modules["hermes_mobile_voice"]
    spec = importlib.util.spec_from_file_location(
        "hermes_mobile_voice",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["hermes_mobile_voice"] = module
    spec.loader.exec_module(module)
    return module
