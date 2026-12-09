"""atomforge's single points against values tensorpotential computes itself
(tests/grace_values.py writes tests/grace_values.json).

Compares absolute energies, forces and stress for every GRACE model in f32,
and the default grace model in f64. The first run downloads about 2.2 GB into
~/.cache/grace.

    uv run pytest --atomforge-runtime tests/test_grace_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest

from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_grace.spec import GRACE

pytestmark = pytest.mark.atomforge_runtime

DATA = json.loads(Path(__file__).with_name("grace_values.json").read_text())

# Same calculator, same build, same structures: the differences are those of
# repeated evaluation and of TensorFlow's reduction order, far below these.
TOLERANCES = {
    "f32": {"energy_per_atom": 1e-4, "forces": 1e-3, "stress": 1e-4},
    "f64": {"energy_per_atom": 1e-9, "forces": 1e-8, "stress": 1e-9},
}

CASES = [
    (model, precision)
    for model, by_precision in DATA["values"].items()
    for precision in by_precision
]


def spec(model: str) -> GRACE:
    return GRACE(model=model)


def structure(name: str) -> StructureData:
    s = DATA["structures"][name]
    return StructureData(
        numbers=s["numbers"], positions=s["positions"], cell=s["cell"], pbc=s["pbc"]
    )


@pytest.fixture
def own_backend():
    """A backend, and so a worker, per test: the shared backend keeps every
    model it has loaded, and all of GRACE's in one TensorFlow process exhaust
    the memory of a CI runner (it was shut down partway through)."""
    from atomforge.backend.subprocess import SubprocessBackend

    with SubprocessBackend() as backend:
        yield backend


@pytest.mark.parametrize(("model", "precision"), CASES)
def test_matches_tensorpotential(own_backend, model, precision):
    from atomforge_builtins.task.single_point import SinglePoint

    tolerance = TOLERANCES[precision]
    for name, expected in DATA["values"][model][precision].items():
        s = structure(name)
        properties = {Property.ENERGY, Property.FORCES}
        if all(s.pbc):
            properties.add(Property.STRESS)
        result = own_backend.execute(
            SinglePoint(structure=s, properties=frozenset(properties)),
            model=spec(model),
            exec_resources=ExecutionResources(
                accelerator="cpu", precision=precision, strict=True
            ),
        )
        n_atoms = len(s.numbers)
        assert (
            abs(result.energy - expected["energy"]) / n_atoms
            <= tolerance["energy_per_atom"]
        ), (name, result.energy, expected["energy"])
        np.testing.assert_allclose(
            result.forces, expected["forces"], rtol=0, atol=tolerance["forces"]
        )
        if "stress" in expected:
            np.testing.assert_allclose(
                result.stress, expected["stress"], rtol=0, atol=tolerance["stress"]
            )


@pytest.mark.parametrize(("model", "precision"), CASES)
def test_energy_is_invariant_under_rotation(model, precision):
    """tensorpotential's own results, outside atomforge: the contracts check
    rotation invariance for each kind's default model only."""
    values = DATA["values"][model][precision]
    n_atoms = len(DATA["structures"]["ethanol"]["numbers"])
    difference = abs(values["ethanol_rotated"]["energy"] - values["ethanol"]["energy"])
    assert difference / n_atoms <= TOLERANCES[precision]["energy_per_atom"]
