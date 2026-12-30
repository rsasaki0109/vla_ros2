"""SmolVLA's and Evo-1's image encoders on OpenVINO, for :mod:`vla_ros2.adapters.vla_cpp`.

On a CPU, vla.cpp spends most of an inference in the image encoder. This runs the same
arithmetic, with the weights of the same GGUF, on OpenVINO, which can use the CPU's matrix
instructions. ``vla-server`` then receives the image features instead of the images. Follows
``src/models/smolvla.cpp`` and ``src/models/evo1.cpp`` of vla.cpp v1.0.0.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vla_ros2.core.errors import ConfigurationError, MissingDependencyError

# Pixel mean and standard deviation, for images in [0, 1].
_NORMALIZATION = {
    "smolvla": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "evo1": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def _import_dependencies() -> tuple[Any, Any]:
    try:
        import gguf
        import openvino
        import openvino.opset13
    except ImportError as exc:
        msg = (
            "Encoding images on OpenVINO requires openvino and gguf. "
            'Install them with: pip install "vla_ros2[vla-cpp-openvino]"'
        )
        raise MissingDependencyError(msg) from exc
    return openvino, gguf


class _Builder:
    """Reads a GGUF and builds OpenVINO layers from its tensors."""

    def __init__(self, path: Path, model: str) -> None:
        self.openvino, self._gguf = _import_dependencies()
        self.ops = self.openvino.opset13
        reader = self._gguf.GGUFReader(path)
        self._fields = reader.fields
        self._tensors = {tensor.name: tensor for tensor in reader.tensors}
        self._model = model
        arch = self._fields.get("general.architecture")
        if arch is None or arch.contents() != model or "vit.pos_embd" not in self._tensors:
            msg = f"{path} is not a GGUF of {model!r} with an image encoder"
            raise ConfigurationError(msg)

    def config(self, name: str) -> Any:
        return self._fields[f"{self._model}.{name}"].contents()

    def tensor(self, name: str) -> NDArray[np.float32]:
        tensor = self._tensors[name]
        data = self._gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        # GGUF lists the fastest axis first.
        shape = tuple(int(size) for size in reversed(tensor.shape))
        return np.ascontiguousarray(data, dtype=np.float32).reshape(shape)

    def weight(self, name: str) -> Any:
        return self.ops.constant(self.tensor(name))

    def ints(self, *values: int) -> Any:
        return self.ops.constant(np.array(values, dtype=np.int64))

    def reshape(self, x: Any, *shape: int) -> Any:
        return self.ops.reshape(x, self.ints(*shape), False)

    def transpose(self, x: Any, *axes: int) -> Any:
        return self.ops.transpose(x, self.ints(*axes))

    def linear(self, x: Any, name: str) -> Any:
        product = self.ops.matmul(x, self.weight(f"{name}.weight"), False, True)
        return self.ops.add(product, self.weight(f"{name}.bias"))

    def layer_norm(self, x: Any, name: str, eps: float) -> Any:
        normed = self.ops.mvn(x, self.ints(-1), True, eps, "inside_sqrt")
        scaled = self.ops.multiply(normed, self.weight(f"{name}.weight"))
        return self.ops.add(scaled, self.weight(f"{name}.bias"))

    def attention(self, q: Any, k: Any, v: Any, tokens: int, hidden: int) -> Any:
        """``q``, ``k`` and ``v`` are [1, heads, tokens, head size]."""

        x = self.ops.scaled_dot_product_attention(q, k, v, causal=False)
        return self.reshape(self.transpose(x, 0, 2, 1, 3), 1, tokens, hidden)

    def image(self) -> Any:
        size = self.image_size
        return self.ops.parameter([1, 3, size, size], self.openvino.Type.f32, name="image")

    def patches(self, image: Any, patch: int, count: int, hidden: int) -> Any:
        kernel = self.weight("vit.patch_embd.weight")
        x = self.ops.convolution(image, kernel, [patch, patch], [0, 0], [0, 0], [1, 1])
        x = self.transpose(self.reshape(x, 1, hidden, count), 0, 2, 1)
        return self.ops.add(x, self.weight("vit.patch_embd.bias"))

    @cached_property
    def image_size(self) -> int:
        return int(self.config("image_size"))


def _build_smolvla(b: _Builder) -> Any:
    ops = b.ops
    hidden, layers, heads, patch, block_size = (
        int(b.config(name))
        for name in ("vit_hidden", "vit_layers", "vit_heads", "patch_size", "vit_pixel_shuffle")
    )
    eps = float(b.config("vit_ln_eps"))
    grid = b.image_size // patch
    tokens = grid * grid

    image = b.image()
    x = ops.add(b.patches(image, patch, tokens, hidden), b.weight("vit.pos_embd"))
    for index in range(layers):
        block = f"vit.blk.{index}"
        normed = b.layer_norm(x, f"{block}.ln1", eps)
        projected = (b.linear(normed, f"{block}.attn_{name}") for name in "qkv")
        q, k, v = (
            b.transpose(b.reshape(part, 1, tokens, heads, hidden // heads), 0, 2, 1, 3)
            for part in projected
        )
        x = ops.add(x, b.linear(b.attention(q, k, v, tokens, hidden), f"{block}.attn_o"))
        mlp = b.linear(b.layer_norm(x, f"{block}.ln2", eps), f"{block}.fc1")
        x = ops.add(x, b.linear(ops.gelu(mlp, "tanh"), f"{block}.fc2"))
    x = b.layer_norm(x, "vit.post_ln", eps)

    # Each block of patches becomes one token.
    blocks = grid // block_size
    x = b.transpose(b.reshape(x, blocks, block_size, blocks, block_size, hidden), 0, 2, 1, 3, 4)
    x = b.reshape(x, blocks * blocks, block_size * block_size * hidden)
    x = ops.matmul(x, b.weight("mm.fc.weight"), False, True)
    return b.openvino.Model([ops.result(x)], [image], "smolvla_vision")


def _build_evo1(b: _Builder) -> Any:
    ops = b.ops
    hidden, layers, heads, patch = (
        int(b.config(name)) for name in ("vit_hidden", "vit_layers", "vit_heads", "patch_size")
    )
    eps = float(b.config("vit_ln_eps"))
    grid = b.image_size // patch
    half = grid // 2
    tokens = grid * grid + 1  # class token first

    image = b.image()
    class_token = ops.constant(b.tensor("vit.class_embd").reshape(1, 1, hidden))
    x = ops.concat([class_token, b.patches(image, patch, tokens - 1, hidden)], 1)
    x = ops.add(x, b.weight("vit.pos_embd"))
    for index in range(layers):
        block = f"vit.blk.{index}"
        qkv = b.linear(b.layer_norm(x, f"{block}.norm1", eps), f"{block}.attn_qkv")
        qkv = b.transpose(b.reshape(qkv, 1, tokens, 3, heads, hidden // heads), 2, 0, 3, 1, 4)
        axis = ops.constant(np.int64(0))
        q, k, v = (ops.gather(qkv, ops.constant(np.int64(i)), axis) for i in range(3))
        attention = b.linear(b.attention(q, k, v, tokens, hidden), f"{block}.attn_proj")
        x = ops.add(x, ops.multiply(attention, b.weight(f"{block}.ls1")))
        mlp = b.linear(b.layer_norm(x, f"{block}.norm2", eps), f"{block}.fc1")
        mlp = b.linear(ops.gelu(mlp, "erf"), f"{block}.fc2")
        x = ops.add(x, ops.multiply(mlp, b.weight(f"{block}.ls2")))

    # Drop the class token; each 2 x 2 block of patches becomes one token.
    x = ops.slice(x, b.ints(1), b.ints(tokens), b.ints(1), b.ints(1))
    x = b.transpose(b.reshape(x, 1, grid, half, 2 * hidden), 0, 2, 1, 3)
    x = b.transpose(b.reshape(x, 1, half, half, 4 * hidden), 0, 2, 1, 3)
    x = b.reshape(x, half * half, 4 * hidden)
    x = b.layer_norm(x, "mm.ln", float(b.config("proj_ln_eps")))
    x = b.linear(ops.gelu(b.linear(x, "mm.fc1"), "erf"), "mm.fc2")
    return b.openvino.Model([ops.result(x)], [image], "evo1_vision")


class ImageEncoder:
    """Turns prepared images (HWC, [0, 1]) into the features ``vla-server`` expects."""

    def __init__(self, gguf_path: str | Path, model: str, *, threads: int | None = None) -> None:
        openvino, _ = _import_dependencies()
        path = Path(gguf_path).expanduser()
        if not path.is_file():
            msg = f"vision_gguf not found: {path}"
            raise ConfigurationError(msg)
        builder = _Builder(path, model)
        network = (_build_smolvla if model == "smolvla" else _build_evo1)(builder)
        mean, std = _NORMALIZATION[model]
        self._mean, self._std = np.array(mean, np.float32), np.array(std, np.float32)
        # OpenVINO picks bf16 by itself where the CPU has instructions for it.
        options: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if threads is not None:
            options["INFERENCE_NUM_THREADS"] = threads
        self._network = openvino.Core().compile_model(network, "CPU", options)
        size = builder.image_size
        #: Features of a black image, which stands for each view Evo-1 does not get.
        self.blank = self.encode(np.zeros((size, size, 3), np.float32))

    def encode(self, image: NDArray[np.float32]) -> NDArray[np.float32]:
        pixels = ((image - self._mean) / self._std).transpose(2, 0, 1)[None]
        features: NDArray[np.float32] = np.array(
            self._network(np.ascontiguousarray(pixels, dtype=np.float32))[0], dtype=np.float32
        )
        return features
