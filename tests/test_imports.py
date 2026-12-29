import importlib
import pkgutil

import imageanalysis

MODULES = sorted(
    module.name
    for module in pkgutil.walk_packages(
        imageanalysis.__path__, prefix=f"{imageanalysis.__name__}."
    )
)


def test_package_has_modules() -> None:
    assert MODULES


def test_import_package() -> None:
    assert importlib.import_module("imageanalysis") is not None


def test_import_all_modules() -> None:
    failures: list[tuple[str, Exception]] = []
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append((name, exc))
    assert not failures, failures


def test_top_level_module_names_unique() -> None:
    assert len(MODULES) == len(set(MODULES))
