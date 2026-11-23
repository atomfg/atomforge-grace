from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_grace.models import GRACE3LModel
from atomforge_grace.grace_3l.definitions import model_kind


class GRACE3L(ModelSpec):
    """The three-layer GRACE foundation models, which are published in fp32 only."""

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["grace-3l"] = model_kind
    model: Annotated[GRACE3LModel, Variant] = Field(
        # The most accurate GRACE model on Matbench Discovery (F1 0.925).
        default="GRACE-3L-OMAT-large-ft-AM",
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
