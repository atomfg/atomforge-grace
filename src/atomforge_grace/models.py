"""The GRACE foundation models, on the host side: names, where tensorpotential
downloads them from, and what they were trained on. No model package is
imported here, so the mapping can be tested without TensorFlow.

The names and URLs are those of tensorpotential 0.6.2.2
(tensorpotential/calculator/foundation_models.py), unchanged from 0.6.2.1.
Its archives live on immutable Hugging Face tags, so pinning tensorpotential
in the ``tested`` profile pins the weights. 0.6.2.2 is the minimum: before
it, concurrent downloads into one cache could store one model under another
model's name (ICAMS/grace-tensorpotential#44).
"""

from typing import Literal, get_args

from atomforge_core.model.metadata import VariantInfo

TENSORPOTENTIAL_VERSION = "0.6.2.2"

_HF = "https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve"
# The SavedModel archives of every current model (re-exported in "v5").
_MODEL_TAG = "model-v5-uq-v6"

# The current 1L and 2L models: an fp32 build under the plain name and an fp64
# build under "<name>-fp64". The three-layer models: fp32 only.
GRACEModel = Literal[
    "GRACE-1L-OMAT-medium-base",
    "GRACE-1L-OMAT-medium-ft-E",
    "GRACE-1L-OMAT-medium-ft-AM",
    "GRACE-1L-OMAT-large-base",
    "GRACE-1L-OMAT-large-ft-E",
    "GRACE-1L-OMAT-large-ft-AM",
    "GRACE-1L-SMAX-large",
    "GRACE-1L-SMAX-OMAT-large",
    "GRACE-2L-OMAT-medium-base",
    "GRACE-2L-OMAT-medium-ft-E",
    "GRACE-2L-OMAT-medium-ft-AM",
    "GRACE-2L-OMAT-large-base",
    "GRACE-2L-OMAT-large-ft-E",
    "GRACE-2L-OMAT-large-ft-AM",
    "GRACE-2L-SMAX-large",
    "GRACE-2L-SMAX-medium",
    "GRACE-2L-SMAX-OMAT-large",
    "GRACE-2L-SMAX-OMAT-medium",
    "GRACE-3L-OMAT-large",
    "GRACE-3L-OMAT-large-ft-AM",
]
GRACE_MODELS: tuple[str, ...] = get_args(GRACEModel)
FP32_ONLY_MODELS = frozenset({"GRACE-3L-OMAT-large", "GRACE-3L-OMAT-large-ft-AM"})


def has_fp64(model: str) -> bool:
    """Whether tensorpotential publishes an fp64 build of ``model``."""
    return model in GRACE_MODELS and model not in FP32_ONLY_MODELS


def build_name(model: str, precision: str) -> str:
    """The tensorpotential name of the build that runs at ``precision``
    ("f32" or "f64")."""
    if precision == "f64":
        if not has_fp64(model):
            raise ValueError(f"{model} has no fp64 build")
        return f"{model}-fp64"
    if precision == "f32":
        return model
    raise ValueError(f"GRACE models run in f32 or f64, not {precision!r}")


def model_url(build: str) -> str:
    """The SavedModel archive tensorpotential downloads for a build."""
    return f"{_HF}/{_MODEL_TAG}/models/{build}-model.tar.gz"


def _training(model: str) -> tuple[tuple[str, ...], str | None, str]:
    """Training data, level of theory and a description, from the GRACEmaker
    foundation-model docs: OMAT models are trained on OMat24 (PBE/PBE+U);
    -ft-E refits -base with more weight on energies; -ft-AM fine-tunes the
    OMAT base on sAlex and MPtrj; SMAX is a maximum-entropy dataset, whose
    level of theory the docs do not state."""
    if "-SMAX-OMAT-" in model:
        return ("SMAX", "OMat24"), None, "Trained on SMAX and OMat24."
    if "-SMAX-" in model:
        return ("SMAX",), None, "Trained on SMAX."
    if model.endswith("-ft-AM"):
        return (
            ("OMat24", "sAlex", "MPtrj"),
            "PBE/PBE+U",
            "Fitted on OMat24, fine-tuned on sAlex and MPtrj.",
        )
    if model.endswith("-ft-E"):
        return (
            ("OMat24",),
            "PBE/PBE+U",
            "The base model refitted with more weight on energies.",
        )
    return ("OMat24",), "PBE/PBE+U", "Fitted on OMat24."


def variant_info(spec) -> VariantInfo:
    training_data, level_of_theory, description = _training(spec.model)
    return VariantInfo(
        description=description,
        training_data=training_data,
        level_of_theory=level_of_theory,
        # The fp32 build's archive; the fp64 build of the same model is
        # model_url(build_name(model, "f64")).
        checkpoint=model_url(spec.model),
    )
