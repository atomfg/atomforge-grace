# atomforge-grace

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[GRACE](https://github.com/ICAMS/grace-tensorpotential) foundation interatomic
potentials (Graph Atomic Cluster Expansion), which run on TensorFlow through
`tensorpotential`.

```python
from atomforge_grace.spec import GRACE

model = GRACE()                                   # GRACE-2L-SMAX-OMAT-medium
model = GRACE(model="GRACE-2L-OMAT-large-ft-AM")
model = GRACE(model="GRACE-3L-OMAT-large-ft-AM")  # fp32 only
```

| Kind | Models | Properties | Resources |
|---|---|---|---|
| `grace` | the 20 current models | energy, forces, stress | cpu, cuda: f32, and f64 for the one- and two-layer models |

`atomforge model variants grace` lists the models, with their training data
and the precisions of each.

## Spec

| Field | Role | Values | Default |
|---|---|---|---|
| `model` | variant | tensorpotential's full model names (see `atomforge_grace/models.py`) | `GRACE-2L-SMAX-OMAT-medium` |
| `weights` | local weights | `LocalWeights(<SavedModel directory>)`, e.g. a model fine-tuned with gracemaker | `None` |
| `environment_profile` | | `"tested"`, `"latest"` | `"tested"` |

Precision is not a spec field: the precision atomforge resolves chooses the
build (see the model notes).

## Layout

```
src/atomforge_grace/
├── models.py        # model names, archive URLs, training data (host)
├── environment.py   # the worker environment (host)
├── resources.py     # atomforge resource names -> TensorFlow device and build
├── probe.py         # which accelerators TensorFlow sees (worker)
├── executor.py      # runs the model; the only module that imports tensorpotential (worker)
├── spec.py          # the GRACE spec
├── definitions.py   # properties, resource capabilities (per model), metadata
└── manifest.py      # the manifest of kind "grace"
```

## Run the tests

```bash
uv run pytest                            # wiring and host-side tests
uv run pytest --atomforge-environment    # + the worker environment resolves
uv run pytest --atomforge-runtime        # + runs the models
```

The runtime tests download, into `~/.cache/grace`, the two models the
contracts run (the default, in fp32 and fp64, and `GRACE-3L-OMAT-large-ft-AM`)
and, for `test_grace_values.py`, every model in fp32 and the default
`grace` model in fp64: about 2.2 GB in all. The local weights test keeps a
copy of those models' archives in `~/.cache/atomforge-grace-tests`.
`tests/grace_values.py` recomputes `tests/grace_values.json` with
tensorpotential alone; its docstring has the command.

## Model notes

Sources: the [GRACEmaker foundation model docs](https://gracemaker.readthedocs.io/en/latest/gracemaker/foundation/),
the [Hugging Face model repository](https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models),
the [paper](https://arxiv.org/abs/2508.17936), and the source of
`tensorpotential` 0.6.2.2 (`tensorpotential/calculator/foundation_models.py`
and `asecalculator.py`).

**Package.** `tensorpotential` 0.6.2.2 (November 2026), requiring
`tensorflow<2.22`, and `tensorflow[and-cuda]` on Linux. The `tested` pins
are what resolved next to tensorpotential 0.6.2.1 (which required
`tensorflow<=2.20`), on macOS and for Linux x86_64 (where it adds the NVIDIA
CUDA wheels); the runtime tests pass with them and 0.6.2.2. TensorFlow 2.20
has wheels for CPython 3.9 to 3.13, hence the `latest` cap below 3.14.

0.6.2.2 is the minimum version. Before it, every download went through one
temporary archive in the cache, so concurrent downloads of different models
(for example a Slurm array, one job per model, on an empty shared cache)
could store one model under another model's name, and later loads used it
without error ([ICAMS/grace-tensorpotential#44](https://github.com/ICAMS/grace-tensorpotential/issues/44),
[#2](https://github.com/atomfg/atomforge-grace/issues/2)). Delete a cache
that saw concurrent downloads with an earlier version.

**Models.** tensorpotential 0.6.2.2 knows 44 models in three
families, which differ in the precisions they are published in:

- 18 current one- and two-layer models (OMAT `-base`, `-ft-E`, `-ft-AM` in
  medium and large, and six SMAX/SMAX-OMAT models), each as an fp32 build
  under the plain name and an fp64 build under `<name>-fp64`.
- 2 three-layer models, fp32 only.

  Both are kind `grace`. Its resource capabilities are a function of the
  spec (`definitions.resource_capabilities`): f32 and f64 for the one- and
  two-layer models, f32 for the three-layer models. With default resources a
  three-layer model runs in f32; a non-strict request for f64 falls back to
  f32 with a message in the provenance, and a strict one raises.
- 6 older "small" models (FS, 1L/2L OAM and OMAT, February 2025), fp64 only,
  which the docs say "will be retired". Not included.

Model names, from the docs: OMAT models are fitted on OMat24; `-ft-E` refits
`-base` with more weight on energies; `-ft-AM` fine-tunes the OMat24 base on
sAlex and MPtrj; SMAX is a maximum-entropy dataset, and the docs recommend the
SMAX-OMAT models for general use (hence the default). The level of theory is
recorded as PBE/PBE+U for the OMat24-based models (OMat24, sAlex and MPtrj
are PBE/PBE+U); the docs do not state it for SMAX, so it is left empty.

**Precision.** A GRACE SavedModel computes in the dtype it was exported in.
The executor loads the build for the resolved precision: the plain name for
f32, `-fp64` for f64. The docs report a negligible difference between them.
With atomforge's default resolution (the highest precision), a one- or
two-layer model runs the fp64 build; ask for `precision="f32"` for the faster
fp32 build.

**Calling.** `tensorpotential.calculator.foundation_models.grace_fm(name)`
downloads the archive and returns a `TPCalculator`, an ASE calculator, with
its default padding options. Local weights go to `TPCalculator(model=path)`
with the same options and uncertainty quantification off, as in `grace_fm`.

**Outputs.** Energy (eV), forces (eV/Å) and stress (eV/Å³). `TPCalculator`
converts the model's virial to ASE's sign and Voigt order; the executor
returns the 3×3 form. For a cell without volume tensorpotential returns zero
stress, so the executor raises for stress on a structure that is not fully
periodic. Per-atom energies are not declared.

**Forces and symmetry.** Forces are the gradient of the energy, and the ACE
basis makes the energy invariant under rotation by construction, so the
default `ModelPhysics` applies. The contracts check this for the default
model and `GRACE-3L-OMAT-large-ft-AM`. For every other model,
`test_grace_values.py` checks with tensorpotential's own results that rotating a molecule leaves its energy
unchanged (largest difference 1.6e-7 eV/atom, in f32).

**Independent check.** `test_grace_values.py` compares atomforge's single
points with tensorpotential's `grace_fm` for every model in f32 and the
default model in f64, on a molecule, a bulk crystal and a slab:
absolute energies, forces and stress agree within 1e-4 eV/atom, 1e-3 eV/Å and
1e-4 eV/Å³ in f32 (1e-9, 1e-8, 1e-9 in f64).

**Inputs.** Periodic and non-periodic structures. tensorpotential changes
the `Atoms` it is given: it sets `pbc=True` and, for a fully non-periodic
structure, replaces the cell with a large box and recentres the atoms
(`tensorpotential.utils.enforce_pbc`). The executor builds new `Atoms` for
every `compute` and decides periodicity from `StructureData`, so atomforge
is not affected; a script that uses `grace_fm` directly should check `pbc`
before calculating. No charge or spin. The
docs say the models "cover most of the periodic table"; the cutoff is 6 Å, or
5.0 to 7.5 Å depending on the element for SMAX models.

**Resources.** CPU everywhere. CUDA on Linux through `tensorflow[and-cuda]`;
declared but **not yet run on an NVIDIA GPU**. No ROCm, and no MPS:
tensorpotential does not install `tensorflow-metal`. The plugin has its own
TensorFlow probe (`probe.py`), since atomforge ships only a torch probe.

**Process-wide state.** Importing tensorpotential sets
`TF_USE_LEGACY_KERAS=1`, enables TensorFlow's NumPy behaviour and disables
TF32. The last makes f32 strict; there is no `matmul_precision` setting. All
sessions in this environment want the same state and nothing changes it
afterwards, so nothing is restored around `compute`.

**Weights.** tensorpotential downloads SavedModel archives from immutable
Hugging Face tags (`model-v5-uq-v6`) that are fixed per package version, so
the `tested` pin of tensorpotential pins the weights; `latest` gets whatever
the newer package points at. They are cached by name in `~/.cache/grace` (or
`$GRACE_CACHE`), with a provenance file that tensorpotential checks.

**Local weights.** `TPCalculator` loads a SavedModel directory, which is
whole (no base architecture needed); `LocalWeights` hashes the directory.
Its precision is that of the SavedModel, not the resolved one, and cannot be
read from the directory: the capabilities are those of the `model` it was
fine-tuned from. Load an fp64 model with `precision="f64"` and an fp32 one
with `"f32"`, or the provenance records the wrong precision. The docs do not say what gracemaker's fine-tuning
writes; see the open questions.

**Licence.** tensorpotential and the model weights are under the
[Academic Software License](https://github.com/ICAMS/grace-tensorpotential/blob/master/LICENSE.md):
GPLv2 terms with a non-commercial restriction, and reciprocal. atomforge does
not import tensorpotential. This plugin's executor does, which may make the
plugin a work based on it that must be ASL-licensed if distributed. Open
until the plugin is released; the repository is private.

## Open questions

- Whether the plugin must be ASL-licensed if distributed (above).
- What gracemaker's fine-tuning writes (a SavedModel directory, and its
  name), and whether its precision can be read from the directory, so the
  executor could check it against the resolved precision.
- CUDA has not run.
- A TensorFlow probe could live in `atomforge_runtime.probes` beside the
  torch one.
