"""Which accelerators TensorFlow can use in the worker environment."""

from atomforge_core.resources.resource_probes import ProbeResult

NOT_SUPPORTED = {
    "rocm": "GRACE runs on TensorFlow's CUDA build; ROCm is not supported.",
    "mps": "tensorpotential does not install tensorflow-metal; no Apple GPU support.",
}


def tensorflow_probe(model_spec) -> ProbeResult:
    try:
        import tensorflow as tf

        available = {"cpu"}
        reasons = dict(NOT_SUPPORTED)
        if tf.config.list_physical_devices("GPU"):
            available.add("cuda")
        else:
            reasons["cuda"] = "TensorFlow sees no GPU (CUDA)."
        return ProbeResult(available_accelerators=frozenset(available), reasons=reasons)
    except Exception as e:  # noqa: BLE001 - a probe reports, it does not fail
        return ProbeResult(
            available_accelerators=frozenset({"cpu"}),
            reasons={"cuda": f"TensorFlow probe failed: {e}", **NOT_SUPPORTED},
        )
