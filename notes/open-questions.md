# Open questions

Moved from the README before the first release (2026-12-09), which keeps
the README user-facing. Settled: the plugin is Apache-2.0 and its README
states the Academic Software License of tensorpotential and the weights
(engineering log, "Plugin releases: open questions settled").

- What gracemaker's fine-tuning writes (a SavedModel directory, and its
  name), and whether its precision can be read from the directory, so the
  executor could check it against the resolved precision.
- CUDA has not run.
- A TensorFlow probe could live in `atomforge_runtime.probes` beside the
  torch one.
