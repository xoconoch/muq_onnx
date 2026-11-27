import argparse
import json
import os

import torch
import transformers

if int(transformers.__version__.split(".")[0]) >= 5:
    raise SystemExit(
        "MuQ currently requires transformers 4.x; "
        "install it with: pip install 'transformers==4.46.3'"
    )

from muq import MuQ


def parse_layers(value: str, layer_count: int) -> list[int]:
    value = value.strip().lower()
    if value == "all":
        return list(range(layer_count))
    if value == "final":
        return [layer_count - 1]
    layers = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0:
            idx += layer_count
        if idx < 0 or idx >= layer_count:
            raise ValueError(
                f"layer index {idx} out of range (model exposes {layer_count} hidden states)"
            )
        if idx not in layers:
            layers.append(idx)
    if not layers:
        raise ValueError("at least one layer must be selected")
    return layers


class MuQWrapper(torch.nn.Module):
    """Expose a selected subset of MuQ hidden states as ONNX outputs."""

    def __init__(self, model: MuQ, layers: list[int]):
        super().__init__()
        self.model = model
        self.layers = layers

    def forward(self, x):
        output = self.model(x, output_hidden_states=True)
        hidden_states = output.hidden_states
        return tuple(hidden_states[i] for i in self.layers)


def main():
    parser = argparse.ArgumentParser(description="Export MuQ to ONNX")
    parser.add_argument(
        "--model",
        default="OpenMuQ/MuQ-large-msd-iter",
        help="HuggingFace model id or local checkpoint",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Audio window length in seconds (MuQ was trained on 30s windows)",
    )
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument(
        "--layers",
        default="all",
        help="Hidden states to expose: 'all', 'final', or comma-separated indices "
        "(0 is the conv feature output, 1..N are transformer layers)",
    )
    parser.add_argument("--output", default="muq_large_dynamo.onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable the torch.onnx graph optimization pass",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading {args.model} on {device}...")
    muq = MuQ.from_pretrained(args.model)
    muq = muq.to(device).eval()

    # MuQ returns one hidden state per transformer layer plus the initial conv
    # feature output, so the tuple has encoder_depth + 1 entries.
    layer_count = int(muq.config.encoder_depth) + 1
    layers = parse_layers(args.layers, layer_count)
    print(f"Model exposes {layer_count} hidden states; exporting {layers}")

    static_samples = int(args.sample_rate * args.duration)
    wrapper = MuQWrapper(muq, layers).to(device).eval()
    example_inputs = (torch.randn(1, static_samples, device=device),)
    output_names = [f"layer_{idx}" for idx in layers]

    print(
        f"Exporting {args.duration:g}s @ {args.sample_rate} Hz "
        f"({static_samples} samples) -> {args.output}"
    )
    torch.set_grad_enabled(False)
    program = torch.onnx.export(
        wrapper,
        args=example_inputs,
        dynamo=True,
        dynamic_shapes=None,
        input_names=["input_audio"],
        output_names=output_names,
        optimize=not args.no_optimize,
        verify=False,
    )
    program.save(args.output)

    manifest = {
        "model": args.model,
        "sample_rate": args.sample_rate,
        "duration_seconds": args.duration,
        "samples": static_samples,
        "embedding_dim": int(muq.config.encoder_dim),
        "hidden_state_count": layer_count,
        "layer_indices": layers,
        "output_names": output_names,
        "frame_rate_hz": 25,
        "layer_convention": (
            "index 0 is the conv feature output; indices 1..N are transformer "
            "layers, with N being the final layer used by last_hidden_state"
        ),
    }
    manifest_path = os.path.splitext(args.output)[0] + ".json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {args.output} and {manifest_path}")


if __name__ == "__main__":
    main()
