"""Translate atomforge's resource names into TensorFlow's.

Plain strings, so they can be tested on the host without TensorFlow.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "/CPU:0", "cuda": "/GPU:0"}


def tf_device(resolved: ResolvedResources) -> str:
    """The TensorFlow device to place the model on, for tf.device(...)."""
    if resolved.accelerator is None:
        return "/CPU:0"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for GRACE: {resolved.accelerator!r}"
        ) from None


def precision(resolved: ResolvedResources) -> str:
    """ "f32" or "f64": the build of the model to load. Both kinds declare
    precision, so the resolved precision is never None."""
    if resolved.precision not in ("f32", "f64"):
        raise ValueError(f"Unsupported precision for GRACE: {resolved.precision!r}")
    return resolved.precision
