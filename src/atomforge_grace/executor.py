from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_grace.models import build_name
from atomforge_grace.resources import precision, tf_device


class GRACEExecutor(ModelExecutor):
    """Runs a GRACE model through tensorpotential's ASE calculator.

    A GRACE SavedModel computes in the dtype it was exported in, so the
    resolved precision chooses the build: the plain name is the fp32 build,
    "<name>-fp64" the fp64 one.

    Importing tensorpotential sets TF_USE_LEGACY_KERAS=1, enables TensorFlow's
    NumPy behaviour and disables TF32 for the process. Every model session in
    this environment wants the same, and nothing here changes them again, so
    there is no state to restore around compute(). TF32 off is what strict f32
    needs.
    """

    def __init__(self, spec, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import tensorflow as tf
        from tensorpotential.calculator.asecalculator import TPCalculator
        from tensorpotential.calculator.foundation_models import grace_fm

        self._tf = tf
        self._device = tf_device(resolved_resources)
        with tf.device(self._device):
            if spec.weights is None:
                # Downloads the build into ~/.cache/grace (or $GRACE_CACHE).
                self._calc = grace_fm(
                    build_name(spec.model, precision(resolved_resources))
                )
            else:
                # A SavedModel directory, as fine-tuning with gracemaker
                # writes; atomforge has checked its hash. Same options as
                # grace_fm(), which only adds the download.
                self._calc = TPCalculator(
                    model=str(spec.weights.path),
                    pad_neighbors_fraction=0.05,
                    pad_atoms_number=10,
                    max_number_reduction_recompilation=2,
                    enable_uq_if_available=False,
                )

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np
        from ase import Atoms
        from ase.stress import voigt_6_to_full_3x3_stress

        if Property.STRESS in properties and not all(structure.pbc):
            # tensorpotential returns zero stress for a cell without volume
            # instead of failing.
            raise ValueError(
                "GRACE computes stress only for fully periodic structures."
            )

        atoms = Atoms(**structure.to_ase_dict())
        atoms.calc = self._calc
        with self._tf.device(self._device):
            energy = (
                float(atoms.get_potential_energy())
                if Property.ENERGY in properties
                else None
            )
            forces = (
                np.array(atoms.get_forces(), dtype=np.float64)
                if Property.FORCES in properties
                else None
            )
            stress = (
                np.array(
                    voigt_6_to_full_3x3_stress(atoms.get_stress()), dtype=np.float64
                )
                if Property.STRESS in properties
                else None
            )
        return ModelResult(energy=energy, forces=forces, stress=stress)
