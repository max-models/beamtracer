---
title: Installation
description: Create a Python environment and install beamtracer.
---

Create and activate a Python environment:

```bash
python -m venv env
source env/bin/activate
pip install --upgrade pip
```

Install the package and its requirements with pip:

```bash
pip install -e .
```

## Optional extras

| Extra         | Installs                                                          |
| ------------- | ----------------------------------------------------------------- |
| `neutralizer` | `plasma-carafe`, for `beamtracer.neutralizer`               |
| `examples`    | matplotlib, plotly and plasma-plots, for the examples' figures    |
| `test`        | `pytest`, coverage, `pyccel` and the `neutralizer` extra          |
| `docs`        | the notebook runner, plasma-plots and griffe for the API reference |
| `dev`         | formatters and linters, plus the `docs`, `examples` and `test` extras |

```bash
pip install -e ".[dev]"
```

The kernels are compiled with Pyccel on first use and cached in `~/.cache/beamtracer/kernels`
(or `BEAMTRACER_KERNEL_CACHE`); without Pyccel the NumPy versions run.

## A CUDA GPU

The tracer's CUDA version runs on a CUDA GPU through [CuPy](https://cupy.dev/), which is not a
requirement of the package: install the wheel of your CUDA version, e.g.

```bash
pip install cupy-cuda13x
```

and set `tracer_device="gpu"` in the configuration. See [Beam
optics](/beamtracer/beam-optics/#speed-threads-and-the-gpu) for what it takes and how fast it
is.
