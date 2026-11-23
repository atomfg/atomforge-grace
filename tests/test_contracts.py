"""The atomforge-testing contracts for both GRACE kinds.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the worker environment resolves
    uv run pytest --atomforge-runtime        # + runs the models

The runtime run compares results with the references in tests/test_contracts/
and downloads the default variant of each kind (fp32 and, for grace, fp64
builds) into ~/.cache/grace.
"""

import os
from pathlib import Path
import tarfile
import urllib.request

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import ModelManifestCase, ModelPluginContract

from atomforge_grace.grace.manifest import manifest as grace_manifest
from atomforge_grace.grace_3l.manifest import manifest as grace_3l_manifest
from atomforge_grace.models import build_name, model_url

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# The runtime, physics and reference tests run in f32: the only precision of
# grace-3l, and the default GRACE build.
RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")

ARCHIVE_CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "atomforge-grace-tests"
)


def _download(url: str) -> Path:
    target = ARCHIVE_CACHE / url.rsplit("/", 1)[-1]
    if not target.is_file():
        ARCHIVE_CACHE.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
    return target


def grace_local_weights(spec, directory: Path) -> LocalWeights:
    """The variant's own SavedModel (the build the case runs), unpacked into
    a directory: what fine-tuning with gracemaker writes, without the
    fine-tuning."""
    archive = _download(model_url(build_name(spec.model, RUNTIME_RESOURCES.precision)))
    with tarfile.open(archive) as tar:
        (top,) = {name.split("/")[0] for name in tar.getnames()}
        tar.extractall(directory, filter="data")
    return LocalWeights(directory / top)


def case(manifest, entry_point_name):
    return ModelManifestCase(
        manifest=manifest,
        entry_point_name=entry_point_name,
        entry_point_package="atomforge-grace",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=(
            f"atomforge_grace.{entry_point_name}.manifest:manifest"
        ),
        runtime_exec_resources=RUNTIME_RESOURCES,
        # Energy-conserving forces (the gradient of the energy) and rotation
        # invariance by construction (ACE basis): the default ModelPhysics.
        local_weights_factory=grace_local_weights,
    )


class TestGRACE(ModelPluginContract):
    manifest_case = case(grace_manifest, "grace")


class TestGRACE3L(ModelPluginContract):
    manifest_case = case(grace_3l_manifest, "grace_3l")
