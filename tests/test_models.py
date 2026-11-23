"""Host-side tests of the model mapping, without TensorFlow."""

import pytest

from atomforge_core.resources.resource_models import ResolvedResources

from atomforge_grace.grace.definitions import ResourceCapabilities_ as GRACECaps
from atomforge_grace.grace.spec import GRACE
from atomforge_grace.grace_3l.definitions import ResourceCapabilities_ as GRACE3LCaps
from atomforge_grace.grace_3l.spec import GRACE3L
from atomforge_grace.models import GRACE_3L_MODELS, GRACE_MODELS, build_name, model_url
from atomforge_grace.resources import precision, tf_device


def test_one_variant_per_model():
    assert [v.model for v in GRACE.variants()] == list(GRACE_MODELS)
    assert [v.model for v in GRACE3L.variants()] == list(GRACE_3L_MODELS)
    assert len(GRACE_MODELS) == 18 and len(GRACE_3L_MODELS) == 2


def test_variant_ids_are_tensorpotential_names():
    assert GRACE().variant_id == "grace/GRACE-2L-SMAX-OMAT-medium"
    assert GRACE3L().variant_id == "grace-3l/GRACE-3L-OMAT-large-ft-AM"


def test_build_names():
    assert build_name("GRACE-2L-SMAX-OMAT-medium", "f32") == "GRACE-2L-SMAX-OMAT-medium"
    assert (
        build_name("GRACE-2L-SMAX-OMAT-medium", "f64")
        == "GRACE-2L-SMAX-OMAT-medium-fp64"
    )
    with pytest.raises(ValueError, match="no fp64 build"):
        build_name("GRACE-3L-OMAT-large", "f64")


def test_model_urls_are_on_the_immutable_tag():
    assert model_url("GRACE-2L-SMAX-OMAT-medium-fp64") == (
        "https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve/"
        "model-v5-uq-v6/models/GRACE-2L-SMAX-OMAT-medium-fp64-model.tar.gz"
    )


@pytest.mark.parametrize("caps", [GRACECaps, GRACE3LCaps])
def test_every_declared_pair_has_a_translation(caps):
    for accelerator, prec in caps.pairs():
        resolved = ResolvedResources(accelerator=accelerator, precision=prec)
        tf_device(resolved)
        precision(resolved)


def test_grace_3l_declares_f32_only():
    assert {p for _, p in GRACE3LCaps.pairs()} == {"f32"}
    assert {p for _, p in GRACECaps.pairs()} == {"f32", "f64"}


def test_devices():
    assert tf_device(ResolvedResources(accelerator="cuda", precision="f32")) == "/GPU:0"
    assert tf_device(ResolvedResources(accelerator="cpu", precision="f32")) == "/CPU:0"
    with pytest.raises(ValueError, match="mps"):
        tf_device(ResolvedResources(accelerator="mps", precision="f32"))
