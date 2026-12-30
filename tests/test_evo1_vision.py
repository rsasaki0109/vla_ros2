from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vla_ros2 import VLAObservation, load_model
from vla_ros2.adapters.evo1_vision import Evo1Vision
from vla_ros2.core.errors import ConfigurationError

gguf = pytest.importorskip("gguf")
pytest.importorskip("openvino")

HIDDEN, LAYERS, HEADS, PATCH, SIZE, OUT = 32, 2, 4, 112, 448, 6
GRID = SIZE // PATCH


def _weights() -> dict[str, np.ndarray]:
    """A tiny image encoder; shapes as numpy sees them, slowest axis first."""

    shapes: dict[str, tuple[int, ...]] = {
        "vit.patch_embd.weight": (HIDDEN, 3, PATCH, PATCH),
        "vit.patch_embd.bias": (HIDDEN,),
        "vit.class_embd": (1, 1, HIDDEN),
        "vit.pos_embd": (1, GRID * GRID + 1, HIDDEN),
        "mm.ln.weight": (4 * HIDDEN,),
        "mm.ln.bias": (4 * HIDDEN,),
        "mm.fc1.weight": (OUT, 4 * HIDDEN),
        "mm.fc1.bias": (OUT,),
        "mm.fc2.weight": (OUT, OUT),
        "mm.fc2.bias": (OUT,),
    }
    for index in range(LAYERS):
        for name, shape in {
            "norm1.weight": (HIDDEN,),
            "norm1.bias": (HIDDEN,),
            "norm2.weight": (HIDDEN,),
            "norm2.bias": (HIDDEN,),
            "ls1": (HIDDEN,),
            "ls2": (HIDDEN,),
            "attn_qkv.weight": (3 * HIDDEN, HIDDEN),
            "attn_qkv.bias": (3 * HIDDEN,),
            "attn_proj.weight": (HIDDEN, HIDDEN),
            "attn_proj.bias": (HIDDEN,),
            "fc1.weight": (2 * HIDDEN, HIDDEN),
            "fc1.bias": (2 * HIDDEN,),
            "fc2.weight": (HIDDEN, 2 * HIDDEN),
            "fc2.bias": (HIDDEN,),
        }.items():
            shapes[f"vit.blk.{index}.{name}"] = shape
    rng = np.random.default_rng(0)
    weights = {
        name: rng.normal(0, 1 / math.sqrt(math.prod(shape[1:])), shape).astype(np.float32)
        for name, shape in shapes.items()
    }
    # Exactly representable in BF16, the type of the published file.
    return {name: _truncate(value) for name, value in weights.items()}


def _truncate(value: np.ndarray) -> np.ndarray:
    return (value.view(np.uint32) & 0xFFFF0000).view(np.float32)


def _write(path: Path, weights: dict[str, np.ndarray], arch: str = "evo1") -> str:
    writer = gguf.GGUFWriter(path, arch)
    for name, number in {
        "vit_hidden": HIDDEN,
        "vit_layers": LAYERS,
        "vit_heads": HEADS,
        "image_size": SIZE,
        "patch_size": PATCH,
    }.items():
        writer.add_uint32(f"evo1.{name}", number)
    writer.add_float32("evo1.vit_ln_eps", 1e-6)
    writer.add_float32("evo1.proj_ln_eps", 1e-5)
    for name, value in weights.items():
        if value.ndim > 1:
            bf16 = (value.view(np.uint32) >> 16).astype(np.uint16)
            writer.add_tensor(name, bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def _reference(w: dict[str, np.ndarray], image: np.ndarray) -> np.ndarray:
    """The encoder written out in numpy."""

    erf = np.vectorize(math.erf)

    def linear(x: np.ndarray, name: str) -> np.ndarray:
        return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    def norm(x: np.ndarray, name: str, eps: float) -> np.ndarray:
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
        return x * w[f"{name}.weight"] + w[f"{name}.bias"]

    def gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1 + erf(x / math.sqrt(2)))

    pixels = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    patches = pixels.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 4, 1, 3)
    x = np.einsum("yxcij,dcij->yxd", patches, w["vit.patch_embd.weight"]).reshape(-1, HIDDEN)
    x = np.concatenate([w["vit.class_embd"][0], x + w["vit.patch_embd.bias"]])
    x = x + w["vit.pos_embd"][0]
    for index in range(LAYERS):
        block = f"vit.blk.{index}"
        qkv = linear(norm(x, f"{block}.norm1", 1e-6), f"{block}.attn_qkv")
        q, k, v = (p.reshape(len(x), HEADS, -1).swapaxes(0, 1) for p in np.split(qkv, 3, axis=1))
        scores = np.exp(q @ k.swapaxes(1, 2) / math.sqrt(HIDDEN // HEADS))
        attention = (scores / scores.sum(-1, keepdims=True) @ v).swapaxes(0, 1)
        attention = linear(attention.reshape(x.shape), f"{block}.attn_proj")
        x = x + attention * w[f"{block}.ls1"]
        mlp = gelu(linear(norm(x, f"{block}.norm2", 1e-6), f"{block}.fc1"))
        x = x + linear(mlp, f"{block}.fc2") * w[f"{block}.ls2"]
    x = x[1:].reshape(GRID, GRID, HIDDEN)
    # Pixel shuffle: the four patches of a block in the order (0,0), (0,1), (1,0), (1,1).
    x = np.concatenate([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]], axis=-1)
    x = norm(x.reshape(-1, 4 * HIDDEN), "mm.ln", 1e-5)
    return linear(gelu(linear(x, "mm.fc1")), "mm.fc2")


def _image(seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 1, (SIZE, SIZE, 3)).astype(np.float32)


def test_matches_the_encoder_written_in_numpy(tmp_path: Path) -> None:
    weights = _weights()
    vision = Evo1Vision(_write(tmp_path / "evo1.gguf", weights), threads=1)

    expected = _reference(weights, _image())
    features = vision.encode(_image())

    assert features.shape == (GRID * GRID // 4, OUT)
    # OpenVINO may calculate in bf16.
    np.testing.assert_allclose(features, expected, atol=0.03 * expected.std())
    blank = _reference(weights, np.zeros((SIZE, SIZE, 3)))
    np.testing.assert_allclose(vision.blank, blank, atol=0.03 * blank.std())


def test_adapter_sends_features_instead_of_images(tmp_path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "stack": 1}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<img>", "</img>", "<IMG_CONTEXT>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    options: dict[str, Any] = {
        "model": "evo1",
        "action_dim": 7,
        "state_dim": 1,
        "tokenizer": str(tmp_path / "tokenizer.json"),
        "image_keys": ["top", "wrist"],
    }
    gguf_path = _write(tmp_path / "evo1.gguf", _weights())
    plain = load_model("vla_cpp", **options)
    model = load_model("vla_cpp", vision_gguf=gguf_path, vision_threads=1, **options)
    observation = VLAObservation(
        instruction="stack", images={"top": _image(1), "wrist": _image(2)}, state={"state": [0.0]}
    )

    images, features = plain._build_request(observation), model._build_request(observation)

    assert len(images.images) == 3 and not images.precomputed_img_emb
    assert not features.images and features.precomputed_img_emb_n_views == 3
    sent = np.array(features.precomputed_img_emb, np.float32).reshape(3, -1, OUT)
    # The adapter swaps red and blue.
    np.testing.assert_array_equal(sent[0], model._vision.encode(_image(1)[..., ::-1]))
    np.testing.assert_array_equal(sent[1], model._vision.encode(_image(2)[..., ::-1]))
    np.testing.assert_array_equal(sent[2], model._vision.blank)
    assert features.lang_tokens == images.lang_tokens
    assert features.attention_mask == images.attention_mask


def test_wrong_settings_are_refused(tmp_path: Path) -> None:
    options: dict[str, Any] = {"action_dim": 7, "state_dim": 8}
    with pytest.raises(ConfigurationError, match="model='evo1'"):
        load_model("vla_cpp", vision_gguf="evo1.gguf", **options)
    with pytest.raises(ConfigurationError, match="needs vision_gguf"):
        load_model("vla_cpp", model="evo1", vision_threads=2, **options)
    with pytest.raises(ConfigurationError, match="not found"):
        Evo1Vision(tmp_path / "missing.gguf")
    with pytest.raises(ConfigurationError, match="not an Evo-1 GGUF"):
        Evo1Vision(_write(tmp_path / "smolvla.gguf", _weights(), arch="smolvla"))
