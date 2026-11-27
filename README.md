# muq_onnx

ONNX export of the [MuQ](https://github.com/tencent-ailab/MuQ) music embedding model.

The exporter produces a static-shape model that returns one or more hidden
states. `layer_0` is the convolutional feature output; `layer_1` through
`layer_N` are the transformer layers, and layer `N` is the final layer used by
MuQ's `last_hidden_state`.

## Released model

The current release is
[`v0.2.0`](https://github.com/xoconoch/muq_onnx/releases/tag/v0.2.0): 30-second
windows, all 13 hidden states.

```
SHA256 (muq_v0.2.0.onnx):
905540a6afc1383885c5a59870086f634c3060c4d9d757709e2ed73c926097b2
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

MuQ is not compatible with `transformers` 5.x. The requirements file pins
`transformers==4.46.3`; the exporter refuses to run on 5.x instead of failing
deep inside the model.

## Export

```bash
# Default: 30s windows (MuQ's training length), all hidden states
python export_muq.py

# Only the layers that matter for similarity / final embedding
python export_muq.py --layers 0,1,12 --output muq_v0.2.0.onnx

# Final layer only (smallest output set)
python export_muq.py --layers final --output muq_final.onnx
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `OpenMuQ/MuQ-large-msd-iter` | HuggingFace model id or local checkpoint. |
| `--duration` | `30` | Window length in seconds. MuQ was trained on 30s windows. |
| `--sample-rate` | `24000` | MuQ's expected sample rate. |
| `--layers` | `all` | `all`, `final`, or comma-separated hidden-state indices. |
| `--output` | `muq_large_dynamo.onnx` | Output path. |
| `--device` | `cpu` | Export device. |
| `--no-optimize` | off | Disable the ONNX graph optimization pass. |

A sidecar `<output>.json` records the model, window size, layer indices, output
names, embedding dimension, and frame rate. The ONNX inputs are
`input_audio: float32[1, samples]`; the outputs are `layer_<idx>: float32[1, frames, 1024]`.
