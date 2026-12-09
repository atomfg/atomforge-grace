# atomforge-grace

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[GRACE](https://github.com/ICAMS/grace-tensorpotential) foundation interatomic
potentials (Graph Atomic Cluster Expansion), which run on TensorFlow through
`tensorpotential`.

```python
from atomforge_grace import GRACE

model = GRACE()                                   # GRACE-2L-SMAX-OMAT-medium
model = GRACE(model="GRACE-2L-OMAT-large-ft-AM")
model = GRACE(model="GRACE-3L-OMAT-large-ft-AM")  # fp32 only
```

Model kind: `grace`, with the 20 current GRACE models.

Properties:

- energy
- forces
- stress

Resources:

- cpu: f32, and f64 for the one- and two-layer models
- cuda: f32, and f64 for the one- and two-layer models

`atomforge model variants grace` lists the models, with their training data
and the precisions of each.

## Spec

| Field | Role | Values | Default |
|---|---|---|---|
| `model` | variant | tensorpotential's full model names (see `atomforge_grace/models.py`) | `GRACE-2L-SMAX-OMAT-medium` |
| `weights` | local weights | `LocalWeights(<SavedModel directory>)`, e.g. a model fine-tuned with gracemaker | `None` |
| `environment_profile` | | `"tested"`, `"latest"` | `"tested"` |

Precision is not a spec field: the precision atomforge resolves chooses the
build (see the
[model notes](https://github.com/atomfg/atomforge-grace/blob/main/model_notes.md)).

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

The [model notes](https://github.com/atomfg/atomforge-grace/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
models and their archives, precision builds, local weights, outputs, physics,
inputs, resources and global state.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the model downloads its weights, each under its own
terms.

- Code and weights: tensorpotential and the GRACE models are under the
  [Academic Software License](https://github.com/ICAMS/grace-tensorpotential/blob/master/LICENSE.md),
  which allows academic, non-commercial use only. Using them through
  atomforge does not change those terms: anyone who runs a GRACE model with
  this plugin uses tensorpotential and the weights under the Academic
  Software License.
