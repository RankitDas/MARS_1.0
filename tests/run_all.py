"""
tests/run_all.py
================
Run every test of the project in one command, without any test framework.

Each ``tests/test_phaseN.py`` file is a self-contained script with its own
tiny runner, so this script simply executes them one after another and
collects the results.  It has **no third-party dependency** - the project can
be verified on a fresh clone with nothing but the standard library.

Usage
-----
::

    python tests/run_all.py

The exit code is ``0`` when every test passed and ``1`` otherwise.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent

# The order matters: the later phases build on the earlier ones.
PHASES = [
    "test_phase1",
    "test_phase2",
    "test_phase3",
    "test_phase4",
    "test_phase5",
    "test_phase6",
    "test_phase8",
]


def load(name: str) -> ModuleType:
    """Import a test module by path, without needing it on ``sys.path``."""
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_module(name: str) -> tuple[int, int, list[str]]:
    """Run every ``test_*`` function of one module.

    Returns ``(passed, failed, failures)``.
    """
    module = load(name)
    tests = [value for key, value in sorted(module.__dict__.items())
             if key.startswith("test_") and callable(value)]

    passed = 0
    failures: list[str] = []
    for test in tests:
        try:
            test()
            passed += 1
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failures.append(f"{test.__name__}: {exc}")
            print(f"  FAIL  {test.__name__}: {exc}")
        except Exception:
            failures.append(f"{test.__name__}:\n{traceback.format_exc()}")
            print(f"  ERROR {test.__name__}")

    return passed, len(tests) - passed, failures


def main() -> int:
    print("=" * 74)
    print("Running the whole test suite")
    print("=" * 74)

    total_passed = 0
    total_failed = 0
    all_failures: list[str] = []

    for name in PHASES:
        path = TESTS / f"{name}.py"
        if not path.exists():
            print(f"  SKIP  {name}.py does not exist")
            continue

        print()
        print(f"--- {name} " + "-" * (68 - len(name)))
        start = time.perf_counter()
        passed, failed, failures = run_module(name)
        elapsed = time.perf_counter() - start

        total_passed += passed
        total_failed += failed
        all_failures.extend(f"[{name}] {failure}" for failure in failures)
        print(f"  {passed}/{passed + failed} passed in {elapsed:.1f} s")

    print()
    print("=" * 74)
    if total_failed:
        print(f"{total_passed}/{total_passed + total_failed} tests passed "
              f"({total_failed} FAILED)")
        print("=" * 74)
        for failure in all_failures:
            print(f"  {failure}")
        return 1

    print(f"All {total_passed} tests passed.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
