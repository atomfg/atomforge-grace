from atomforge_core.model.metadata import ModelMetadata, Reference
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import Precision, ResourceCapabilities

from atomforge_grace.models import has_fp64

model_kind = "grace"

# tensorpotential's TPCalculator returns energy, forces (the gradient of the
# energy) and stress.
SupportedProperties = frozenset({Property.ENERGY, Property.FORCES, Property.STRESS})


# CPU everywhere; CUDA through tensorflow[and-cuda] on Linux (not run yet, see
# the model notes). No MPS: tensorpotential does not install tensorflow-metal.
# The precisions are the builds tensorpotential publishes: fp32 and fp64 for
# the one- and two-layer models, fp32 only for the three-layer models. Local
# weights get those of the model they were fine-tuned from (their own
# precision cannot be read from the SavedModel; see the model notes).
def resource_capabilities(spec) -> ResourceCapabilities:
    precisions: list[Precision] = ["f32", "f64"] if has_fp64(spec.model) else ["f32"]
    return ResourceCapabilities(
        accelerator=["cpu", "cuda"],
        precision={"cpu": precisions, "cuda": precisions},
    )


Metadata = ModelMetadata(
    id=model_kind,
    name="GRACE",
    method_family="mlip",
    description=(
        "The current GRACE foundation models: one- and two-layer models in "
        "fp32 and fp64 builds, three-layer models in fp32 only."
    ),
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/ICAMS/grace-tensorpotential",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://gracemaker.readthedocs.io/en/latest/gracemaker/foundation/",
            kind="docs",
        ),
        Reference(
            label="Paper: foundation models",
            url="https://arxiv.org/abs/2508.17936",
            kind="paper",
        ),
    ),
)
