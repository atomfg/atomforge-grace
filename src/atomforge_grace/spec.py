from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_grace.models import GRACEModel
from atomforge_grace.definitions import model_kind


class GRACE(ModelSpec):
    """The current GRACE foundation models: one- and two-layer models in fp32 and
    fp64 builds, three-layer models in fp32 only."""

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["grace"] = model_kind
    model: Annotated[GRACEModel, Variant] = Field(
        # The docs' recommendation for general use.
        default="GRACE-2L-SMAX-OMAT-medium",
        description="GRACE foundation model, by tensorpotential's full name.",
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local GRACE SavedModel directory, as written by fine-tuning "
            "with gracemaker, used instead of the foundation model. `model` "
            "then records the model it was fine-tuned from."
        ),
    )
