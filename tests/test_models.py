"""Host-side tests of the model mapping, without TensorFlow."""

import pytest

from atomforge_core.resources.resource_models import ResolvedResources

from atomforge_grace.definitions import resource_capabilities
from atomforge_grace.spec import GRACE
from atomforge_grace.models import GRACE_MODELS, build_name, has_fp64, model_url
from atomforge_grace.resources import precision, tf_device


def test_one_variant_per_model():
    assert [v.model for v in GRACE.variants()] == list(GRACE_MODELS)
    assert len(GRACE_MODELS) == 20


def test_variant_ids_are_tensorpotential_names():
    assert GRACE().variant_id == "grace/GRACE-2L-SMAX-OMAT-medium"
    assert (
        GRACE(model="GRACE-3L-OMAT-large-ft-AM").variant_id
        == "grace/GRACE-3L-OMAT-large-ft-AM"
    )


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


@pytest.mark.parametrize("spec", GRACE.variants(), ids=lambda s: s.model)
def test_every_declared_pair_has_a_translation(spec):
    for accelerator, prec in resource_capabilities(spec).pairs():
        resolved = ResolvedResources(accelerator=accelerator, precision=prec)
        tf_device(resolved)
        precision(resolved)
        build_name(spec.model, prec)


def test_the_three_layer_models_declare_f32_only():
    fp32_only = [m for m in GRACE_MODELS if not has_fp64(m)]
    assert fp32_only == ["GRACE-3L-OMAT-large", "GRACE-3L-OMAT-large-ft-AM"]
    for model in GRACE_MODELS:
        pairs = resource_capabilities(GRACE(model=model)).pairs()
        expected = {"f32", "f64"} if has_fp64(model) else {"f32"}
        assert {p for _, p in pairs} == expected


def test_devices():
    assert tf_device(ResolvedResources(accelerator="cuda", precision="f32")) == "/GPU:0"
    assert tf_device(ResolvedResources(accelerator="cpu", precision="f32")) == "/CPU:0"
    with pytest.raises(ValueError, match="mps"):
        tf_device(ResolvedResources(accelerator="mps", precision="f32"))
