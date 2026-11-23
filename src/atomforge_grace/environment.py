from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_grace.models import TENSORPOTENTIAL_VERSION

# tensorpotential requires tensorflow<=2.20, and tensorflow[and-cuda] on Linux,
# which brings the CUDA libraries there. tf-keras is pinned because
# tensorpotential runs on legacy Keras (it sets TF_USE_LEGACY_KERAS=1).
TESTED_REQUIREMENTS = (
    f"tensorpotential=={TENSORPOTENTIAL_VERSION}",
    "tensorflow==2.20.0",
    "tf-keras==2.20.1",
    "numpy==2.5.5",
    "ase==3.29.0",
)
LATEST_REQUIREMENTS = (
    f"tensorpotential>={TENSORPOTENTIAL_VERSION}",
    "tensorflow>=2.20.0",
    "ase>=3.29.0",
)
TESTED_PYTHON = "==3.12.*"
# Capped below 3.14: tensorflow 2.20 (the newest that tensorpotential allows)
# has wheels for CPython 3.9 to 3.13 only.
LATEST_PYTHON = ">=3.12,<3.14"

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="grace", python=TESTED_PYTHON, requirements=TESTED_REQUIREMENTS
    ),
    "latest": EnvironmentSpec(
        name="grace", python=LATEST_PYTHON, requirements=LATEST_REQUIREMENTS
    ),
}


class GRACEEnvironmentFactory(EnvironmentFactory):
    """One environment for both GRACE kinds."""

    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    )

    def build(self, spec) -> EnvironmentSpec:
        return ENVIRONMENT_PROFILES[spec.environment_profile]
