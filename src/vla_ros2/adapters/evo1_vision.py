"""Evo-1's image encoder on OpenVINO, for :mod:`vla_ros2.adapters.vla_cpp`.

On a CPU, vla.cpp spends most of an Evo-1 inference in the image encoder (InternViT-300M).
This runs the same arithmetic, with the weights of the same GGUF, on OpenVINO, which can use
the CPU's matrix instructions. ``vla-server`` then receives the image features instead of the
images. Follows ``build_internvit_view`` in vla.cpp's ``src/models/evo1.cpp``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vla_ros2.core.errors import ConfigurationError, MissingDependencyError

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _import_dependencies() -> tuple[Any, Any]:
    try:
        import gguf
        import openvino
        import openvino.opset13
    except ImportError as exc:
        msg = (
            "Encoding Evo-1 images on OpenVINO requires openvino and gguf. "
            'Install them with: pip install "vla_ros2[evo1-openvino]"'
        )
        raise MissingDependencyError(msg) from exc
    return openvino, gguf


class _Weights:
    def __init__(self, path: Path) -> None:
        _, self._gguf = _import_dependencies()
        reader = self._gguf.GGUFReader(path)
        self._fields = reader.fields
        self._tensors = {tensor.name: tensor for tensor in reader.tensors}
        arch = self._fields.get("general.architecture")
        if arch is None or arch.contents() != "evo1" or "vit.pos_embd" not in self._tensors:
            msg = f"{path} is not an Evo-1 GGUF with an image encoder"
            raise ConfigurationError(msg)

    def config(self, name: str) -> Any:
        return self._fields[f"evo1.{name}"].contents()

    def tensor(self, name: str) -> NDArray[np.float32]:
        tensor = self._tensors[name]
        data = self._gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        # GGUF lists the fastest axis first.
        shape = tuple(int(size) for size in reversed(tensor.shape))
        return np.ascontiguousarray(data, dtype=np.float32).reshape(shape)


def _build_model(weights: _Weights) -> Any:
    openvino, _ = _import_dependencies()
    ops = openvino.opset13

    hidden, layers, heads, size, patch = (
        int(weights.config(name))
        for name in ("vit_hidden", "vit_layers", "vit_heads", "image_size", "patch_size")
    )
    grid = size // patch
    half = grid // 2
    tokens = grid * grid + 1  # class token first

    def ints(*values: int) -> Any:
        return ops.constant(np.array(values, dtype=np.int64))

    def weight(name: str) -> Any:
        return ops.constant(weights.tensor(name))

    def linear(x: Any, name: str) -> Any:
        product = ops.matmul(x, weight(f"{name}.weight"), False, True)
        return ops.add(product, weight(f"{name}.bias"))

    def layer_norm(x: Any, name: str, eps: float) -> Any:
        normed = ops.mvn(x, ints(-1), True, eps, "inside_sqrt")
        return ops.add(ops.multiply(normed, weight(f"{name}.weight")), weight(f"{name}.bias"))

    image = ops.parameter([1, 3, size, size], openvino.Type.f32, name="image")
    kernel = weight("vit.patch_embd.weight")
    x = ops.convolution(image, kernel, [patch, patch], [0, 0], [0, 0], [1, 1])
    x = ops.transpose(ops.reshape(x, ints(1, hidden, tokens - 1), False), ints(0, 2, 1))
    x = ops.add(x, weight("vit.patch_embd.bias"))
    class_token = ops.constant(weights.tensor("vit.class_embd").reshape(1, 1, hidden))
    x = ops.add(ops.concat([class_token, x], 1), weight("vit.pos_embd"))

    eps = float(weights.config("vit_ln_eps"))
    for index in range(layers):
        block = f"vit.blk.{index}"
        qkv = linear(layer_norm(x, f"{block}.norm1", eps), f"{block}.attn_qkv")
        qkv = ops.reshape(qkv, ints(1, tokens, 3, heads, hidden // heads), False)
        qkv = ops.transpose(qkv, ints(2, 0, 3, 1, 4))
        q, k, v = (
            ops.gather(qkv, ops.constant(np.int64(i)), ops.constant(np.int64(0))) for i in range(3)
        )
        attention = ops.scaled_dot_product_attention(q, k, v, causal=False)
        attention = ops.reshape(
            ops.transpose(attention, ints(0, 2, 1, 3)), ints(1, tokens, hidden), False
        )
        attention = linear(attention, f"{block}.attn_proj")
        x = ops.add(x, ops.multiply(attention, weight(f"{block}.ls1")))
        mlp = ops.gelu(linear(layer_norm(x, f"{block}.norm2", eps), f"{block}.fc1"), "erf")
        x = ops.add(x, ops.multiply(linear(mlp, f"{block}.fc2"), weight(f"{block}.ls2")))

    # Drop the class token; each 2 x 2 block of patches becomes one token.
    x = ops.slice(x, ints(1), ints(tokens), ints(1), ints(1))
    x = ops.reshape(x, ints(1, grid, half, 2 * hidden), False)
    x = ops.reshape(ops.transpose(x, ints(0, 2, 1, 3)), ints(1, half, half, 4 * hidden), False)
    x = ops.reshape(ops.transpose(x, ints(0, 2, 1, 3)), ints(half * half, 4 * hidden), False)
    x = layer_norm(x, "mm.ln", float(weights.config("proj_ln_eps")))
    x = linear(ops.gelu(linear(x, "mm.fc1"), "erf"), "mm.fc2")
    return openvino.Model([ops.result(x)], [image], "evo1_vision")


class Evo1Vision:
    """Turns prepared images (HWC, [0, 1]) into the features ``vla-server`` expects."""

    def __init__(self, gguf_path: str | Path, *, threads: int | None = None) -> None:
        openvino, _ = _import_dependencies()
        path = Path(gguf_path).expanduser()
        if not path.is_file():
            msg = f"Evo-1 GGUF not found: {path}"
            raise ConfigurationError(msg)
        weights = _Weights(path)
        self.image_size = int(weights.config("image_size"))
        # OpenVINO picks bf16 by itself where the CPU has instructions for it.
        options: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if threads is not None:
            options["INFERENCE_NUM_THREADS"] = threads
        self._network = openvino.Core().compile_model(_build_model(weights), "CPU", options)
        # Unused views are always black, so their features are computed once.
        self.blank = self.encode(np.zeros((self.image_size, self.image_size, 3), np.float32))

    def encode(self, image: NDArray[np.float32]) -> NDArray[np.float32]:
        pixels = ((image - _MEAN) / _STD).transpose(2, 0, 1)[None]
        features: NDArray[np.float32] = np.array(
            self._network(np.ascontiguousarray(pixels, dtype=np.float32))[0], dtype=np.float32
        )
        return features
