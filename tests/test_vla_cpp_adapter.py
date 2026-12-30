from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vla_ros2 import VLAObservation, load_model
from vla_ros2.adapters.vla_cpp import _messages, resize_with_pad
from vla_ros2.core.errors import AdapterError, ConfigurationError
from vla_ros2.core.types import ChunkContinuation

zmq = pytest.importorskip("zmq")
tokenizers = pytest.importorskip("tokenizers")

Handler = Callable[[Any, Any], None]


@pytest.fixture
def tokenizer_file(tmp_path: Path) -> str:
    vocab = {"[UNK]": 0, "stack": 1, "cube": 2, "\n": 3}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Split(
        tokenizers.Regex(r" |(?=\n)"), "removed"
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return str(path)


@pytest.fixture
def server() -> Iterator[Any]:
    """A fake vla-server: ``serve(handler)`` answers requests until the test ends."""

    context = zmq.Context()
    stop = threading.Event()
    threads: list[threading.Thread] = []

    def serve(handler: Handler) -> tuple[str, list[Any]]:
        socket = context.socket(zmq.REP)
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        received: list[Any] = []

        def loop() -> None:
            request_cls, response_cls = _messages()
            while not stop.is_set():
                if not socket.poll(20):
                    continue
                request = request_cls.FromString(socket.recv())
                received.append(request)
                response = response_cls(request_id=request.request_id)
                handler(request, response)
                socket.send(response.SerializeToString())
            socket.close(0)

        thread = threading.Thread(target=loop)
        thread.start()
        threads.append(thread)
        return f"tcp://127.0.0.1:{port}", received

    yield serve
    stop.set()
    for thread in threads:
        thread.join()
    context.term()


def _fill(response: Any, rows: int = 4, width: int = 32) -> None:
    response.chunk_size = rows
    response.action_dim = width
    response.action_chunk.extend(np.arange(rows * width, dtype=np.float32).tolist())
    response.latency_ms_total = 12.0


def _observation(**overrides: Any) -> VLAObservation:
    values: dict[str, Any] = {
        "instruction": "stack cube",
        "images": {"primary": np.full((240, 320, 3), 255, dtype=np.uint8)},
        "state": {"state": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
    }
    return VLAObservation(**{**values, **overrides})


def _load(address: str, tokenizer: str, **kwargs: Any) -> Any:
    return load_model(
        "vla_cpp", address=address, tokenizer=tokenizer, action_dim=6, state_dim=6, **kwargs
    )


def test_round_trip(server: Any, tokenizer_file: str) -> None:
    address, received = server(lambda _, response: _fill(response))
    # device / pretrained / unnorm_key are what the ROS2 node always passes.
    model = _load(
        address, tokenizer_file, control_hz=10.0, device="cuda:0", pretrained="", unnorm_key=""
    )

    chunk = model.predict(observation=_observation())

    assert chunk.to_numpy().shape == (4, 6)
    np.testing.assert_array_equal(chunk.to_numpy()[1], np.arange(32, 38))  # padding columns cut
    assert chunk.actions[1].dt == pytest.approx(0.1)
    request = received[0]
    assert list(request.lang_tokens) == [1, 2, 3]  # prompt ends with a newline
    assert list(request.state) == [1, 2, 3, 4, 5, 6] + [0] * 26
    image = request.images[0]
    assert (image.encoding, image.height, image.width) == (2, 512, 512)
    pixels = np.frombuffer(image.data, dtype=np.float32).reshape(512, 512, 3)
    assert pixels[:128].max() == 0.0  # 4:3 frame: padding is on top
    assert pixels[128:].min() == 1.0


def test_continuation_is_sent_in_the_reply_width(server: Any, tokenizer_file: str) -> None:
    address, received = server(lambda _, response: _fill(response))
    model = _load(address, tokenizer_file)
    left = model.predict(observation=_observation()).to_numpy()[1:]
    assert not received[0].HasField("rtc")

    model.predict_continuation(
        _observation(),
        ChunkContinuation(actions=left, inference_delay=1, execution_horizon=2),
    )

    rtc = received[1].rtc
    rows = np.asarray(rtc.prev_chunk, dtype=np.float32).reshape(3, 32)
    np.testing.assert_array_equal(rows[:, :6], left)
    assert not rows[:, 6:].any()
    assert (rtc.inference_delay, rtc.execution_horizon) == (1, 2)


def test_images_follow_image_keys_order(server: Any, tokenizer_file: str) -> None:
    address, received = server(lambda _, response: _fill(response))
    model = _load(address, tokenizer_file, image_keys=["top", "wrist"])
    images = {"wrist": np.ones((8, 8, 3), np.float32), "top": np.zeros((8, 8, 3), np.float32)}

    model.predict(observation=_observation(images=images))

    top, wrist = (np.frombuffer(i.data, np.float32) for i in received[0].images)
    assert top.max() == 0.0
    assert wrist.min() == 1.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"images": {}}, "no image 'primary'"),
        ({"images": {"primary": np.zeros((8, 8), np.uint8)}}, "HWC RGB"),
        ({"images": {"primary": np.full((8, 8, 3), 255.0)}}, r"\[0, 1\]"),
        ({"state": {}}, "no state 'state'"),
        ({"state": {"state": [0.0] * 7}}, "has 7 values, expected 6"),
    ],
)
def test_bad_observation_is_rejected(
    tokenizer_file: str, overrides: dict[str, Any], match: str
) -> None:
    model = _load("tcp://127.0.0.1:1", tokenizer_file)
    with pytest.raises(ValueError, match=match):
        model.predict(observation=_observation(**overrides))


def _nan(_: Any, response: Any) -> None:
    _fill(response)
    response.action_chunk[0] = float("nan")


def _error(_: Any, response: Any) -> None:
    response.error = "state length 6 != expected 32"


def _wrong_id(_: Any, response: Any) -> None:
    _fill(response)
    response.request_id += 1


@pytest.mark.parametrize(
    ("handler", "match"),
    [
        (_nan, "non-finite"),
        (_error, "state length"),
        (_wrong_id, "answered request"),
        (lambda _, response: _fill(response, width=5), "at least 6"),
        (lambda _, response: None, "returned 0 values"),
    ],
)
def test_bad_reply_is_an_error(
    server: Any, tokenizer_file: str, handler: Handler, match: str
) -> None:
    address, _ = server(handler)
    with pytest.raises(AdapterError, match=match):
        _load(address, tokenizer_file).predict(observation=_observation())


def test_timeout_then_recovery(server: Any, tokenizer_file: str) -> None:
    release = threading.Event()

    def slow_first(request: Any, response: Any) -> None:
        if request.request_id == 1:
            release.wait(5)
        _fill(response)

    address, _ = server(slow_first)
    model = _load(address, tokenizer_file, timeout_sec=0.3)
    with pytest.raises(AdapterError, match="is it running"):
        model.predict(observation=_observation())
    release.set()  # the late reply to request 1 must not be taken for request 2's
    assert len(model.predict(observation=_observation()).actions) == 4


@pytest.mark.parametrize("address", ["tcp://192.168.1.5:5555", "tcp://*:5555", "gpu-box"])
def test_remote_server_is_refused(address: str, tokenizer_file: str) -> None:
    with pytest.raises(ConfigurationError, match="on-robot"):
        _load(address, tokenizer_file)


def test_dims_are_required() -> None:
    with pytest.raises(ConfigurationError, match="action_dim and state_dim"):
        load_model("vla_cpp")


def test_resize_matches_half_pixel_bilinear() -> None:
    row = np.array([0.0, 1.0], dtype=np.float32)
    image = np.repeat(np.tile(row, (2, 1))[..., None], 3, axis=2)
    # torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False)
    np.testing.assert_allclose(resize_with_pad(image, 4)[0, :, 0], [0.0, 0.25, 0.75, 1.0])


@pytest.fixture
def evo1_tokenizer_file(tmp_path: Path) -> str:
    vocab = {"[UNK]": 0, "stack": 1, "cube": 2}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<img>", "</img>", "<IMG_CONTEXT>"])
    path = tmp_path / "evo1_tokenizer.json"
    tokenizer.save(str(path))
    return str(path)


def test_evo1_request(server: Any, evo1_tokenizer_file: str) -> None:
    address, received = server(lambda _, response: _fill(response, width=24))
    model = _load(address, evo1_tokenizer_file, model="evo1", image_keys=["top", "wrist"])
    red = np.zeros((8, 16, 3), np.uint8)
    red[..., 0] = 255
    images = {"top": red, "wrist": np.ones((8, 8, 3), np.float32)}

    chunk = model.predict(observation=_observation(images=images))

    assert chunk.to_numpy().shape == (4, 6)
    request = received[0]
    assert list(request.state) == [1, 2, 3, 4, 5, 6] + [0] * 18
    top, wrist, unused = (
        np.frombuffer(i.data, np.float32).reshape(448, 448, 3) for i in request.images
    )
    assert (top == [0, 0, 1]).all()  # no padding; red and blue swapped
    assert wrist.min() == 1.0
    assert not unused.any()
    tokens, mask = np.array(request.lang_tokens), np.array(request.attention_mask)
    assert tokens[-2:].tolist() == [1, 2]
    assert mask.shape == (1024,)
    assert mask[: len(tokens)][tokens == 5].tolist() == [1] * 512 + [0] * 256
    assert mask[: len(tokens)][tokens != 5].all()
    assert not mask[len(tokens) :].any()


def test_evo1_needs_its_own_tokenizer(tokenizer_file: str) -> None:
    model = _load("tcp://127.0.0.1:1", tokenizer_file, model="evo1")
    with pytest.raises(AdapterError, match="InternVL3"):
        model.predict(observation=_observation())


def test_unknown_model_and_too_many_images(tokenizer_file: str) -> None:
    with pytest.raises(ConfigurationError, match="model must be one of"):
        _load("tcp://127.0.0.1:1", tokenizer_file, model="pi0")
    with pytest.raises(ConfigurationError, match="at most 3 images"):
        _load("tcp://127.0.0.1:1", tokenizer_file, model="evo1", image_keys=list("abcd"))
