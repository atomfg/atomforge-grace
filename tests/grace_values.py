"""Reference values computed with tensorpotential itself, outside atomforge.

Run in a scratch environment with the ``tested`` pins (not the plugin's):

    uv run --isolated --no-project --python 3.12 \
        --with "tensorpotential==0.6.2.1" --with "tensorflow==2.20.0" \
        --with "tf-keras==2.20.1" --with "numpy==2.5.5" --with "ase==3.29.0" \
        --with-editable ../../atomforge/packages/atomforge-core \
        python tests/grace_values.py

It evaluates every GRACE model (fp32 builds; the default grace model also at
fp64) with tensorpotential's documented ``grace_fm`` calculator on fixed
structures, and writes the results to tests/grace_values.json, which
test_grace_values.py compares with atomforge. Downloads about 2.2 GB into
~/.cache/grace.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, molecule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atomforge_grace.models import GRACE_3L_MODELS, GRACE_MODELS  # noqa: E402

OUT = Path(__file__).with_name("grace_values.json")
DEFAULT_F64 = "GRACE-2L-SMAX-OMAT-medium"


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(0)
    ethanol = molecule("CH3CH2OH")
    ethanol.center(vacuum=6.0)
    ethanol.pbc = False
    ethanol.positions += rng.normal(0.0, 0.03, ethanol.positions.shape)

    nacl = bulk("NaCl", "rocksalt", a=5.7, cubic=True)
    nacl.positions += rng.normal(0.0, 0.05, nacl.positions.shape)
    nacl.set_cell(
        nacl.cell[:] @ np.array([[1.0, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.99]]),
        scale_atoms=True,
    )

    cu = fcc111("Cu", size=(2, 2, 3), vacuum=6.0, periodic=True)
    cu.positions += rng.normal(0.0, 0.05, cu.positions.shape)

    # For the rotation invariance of every model, which the contracts check
    # for the default variants only.
    rotated = ethanol.copy()
    rotated.rotate(37.0, (1.0, 2.0, 0.5), center="COP")
    return {"ethanol": ethanol, "nacl": nacl, "cu_slab": cu, "ethanol_rotated": rotated}


def as_dict(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": atoms.cell[:].tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def evaluate(build: str, atoms_by_name: dict[str, Atoms]) -> dict:
    from tensorpotential.calculator.foundation_models import grace_fm

    calc = grace_fm(build)
    results = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        # Decided before calculating: tensorpotential sets pbc=True on the
        # Atoms it is given (and boxes and recentres a non-periodic one).
        periodic = bool(atoms.pbc.all())
        atoms.calc = calc
        entry = {
            "energy": float(atoms.get_potential_energy()),
            "forces": atoms.get_forces().tolist(),
        }
        if periodic:
            # 3x3, ASE's sign convention.
            entry["stress"] = atoms.get_stress(voigt=False).tolist()
        results[name] = entry
    return results


def main() -> None:
    atoms_by_name = structures()
    runs = [(model, "f32", model) for model in GRACE_MODELS + GRACE_3L_MODELS]
    runs.append((DEFAULT_F64, "f64", f"{DEFAULT_F64}-fp64"))
    values = {}
    for model, precision, build in runs:
        values.setdefault(model, {})[precision] = evaluate(build, atoms_by_name)
    OUT.write_text(
        json.dumps(
            {
                "versions": {
                    p: version(p)
                    for p in (
                        "tensorpotential",
                        "tensorflow",
                        "tf-keras",
                        "numpy",
                        "ase",
                    )
                },
                "structures": {n: as_dict(a) for n, a in atoms_by_name.items()},
                "values": values,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
