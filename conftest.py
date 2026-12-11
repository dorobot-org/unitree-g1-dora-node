"""pytest configuration for the unitree-g1-dora-node standalone package.

Ensures that `from fakes import ...` works both when pytest is invoked
from within this directory and from the repo root.
"""
import sys
import os

# Insert this package's tests/ dir so `from fakes import FakeLocoClient` works
# regardless of whether pytest is invoked from within this directory or from
# the monorepo root. We use the tests/ directory directly (not the package
# root) to avoid colliding with the monorepo root tests/ package.
_this_dir = os.path.dirname(os.path.abspath(__file__))
_tests_dir = os.path.join(_this_dir, "tests")
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)
