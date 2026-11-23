from atomforge_core.model.metadata import ModelMetadata, Reference
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "grace-3l"

# tensorpotential's TPCalculator returns energy, forces (the gradient of the
# energy) and stress.
SupportedProperties = frozenset({Property.ENERGY, Property.FORCES, Property.STRESS})

# CPU everywhere; CUDA through tensorflow[and-cuda] on Linux (not run yet, see
# the model notes). No MPS: tensorpotential does not install tensorflow-metal.
ResourceCapabilities_ = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

Metadata = ModelMetadata(
    id=model_kind,
    name="GRACE (3 layers)",
    method_family="mlip",
    description="The three-layer GRACE foundation models, which are published in fp32 only.",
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
