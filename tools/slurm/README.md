# Cluster launchers

Submit these templates from the repository root. Create log directories first,
activate the desired Python environment, and override the site's partition,
GPU constraint, account, and resource limits as needed. The checked-in resource
requests are examples from the development cluster.

```bash
mkdir -p runs
export OWB_PYTHON="$(command -v python)"
sbatch --partition=YOUR_PARTITION tools/slurm/model_sweep.slurm wildlands \
  --task a --transport openai --model YOUR_MODEL --output runs/model
```

`OWB_PYTHON` defaults to `python` on PATH. `OWB_RENDER_SCRATCH` selects shared
scratch storage for multi-job rendering; the fallback to node-local temporary
storage is suitable only when all stages can access that location. Configure
Blender as described in [the rendering guide](../../docs/rendering.md).
GPU Cycles settings are preserved. No launchers submit jobs automatically.

The old `owb/scripts/*.slurm` and regeneration shell paths are compatibility
launchers with the same scheduler directives. New commands should use this
directory. Existing scientific trace locations and Python module paths remain valid.
