# SmolVLA or Evo-1 without PyTorch (vla.cpp, experimental)

The `vla_cpp` adapter sends observations to a [vla.cpp](https://github.com/VinRobotics/vla.cpp)
`vla-server` running a SmolVLA or [Evo-1](https://github.com/MINT-SJTU/Evo-1) GGUF **on the same
machine**; addresses on other hosts are refused.

```bash
pip install -e ".[vla-cpp]"

# vla-server comes from a vla.cpp release (see the README) or build. Its default bind address is every
# network interface, with no authentication, so bind it to localhost. -hf needs the hf command,
# which the pip install above brings.
vla-server --bind tcp://127.0.0.1:5555 -hf vrfai/smolvla-libero-gguf

ros2 run vla_ros2 vla_runtime_node --ros-args \
  -p model_name:=vla_cpp -p async_chunks:=true -p control_hz:=10.0 \
  -p "model_kwargs_json:='{\"action_dim\": 7, \"state_dim\": 8, \"state_key\": \"joint_position\"}'"
```

- `action_dim` and `state_dim` are the checkpoint's real sizes. `vla-server` prints them at
  startup (`real_state_dim=8 real_action_dim=7`).
- `model` is `smolvla` (default) or `evo1` and must match the served GGUF: images and prompt are
  prepared differently.
- `state_key: joint_position` passes `/joint_states` through unchanged. Order and units must
  match the training data; nothing is converted.
- `image_topic` is the image `primary`. Add further cameras with
  `extra_image_topics_json:='{"wrist": "/wrist/image_raw"}'` and list `image_keys` in the
  checkpoint's camera order: `"image_keys": ["primary", "wrist"]`.
- `scripts/compare_smolvla_backends.py` compares its actions with the PyTorch adapter on
  recorded frames. On two public checkpoints the mean difference was about 0.01 action std
  ([note](../notes/2026-12-27_vla_cpp_adapter.md)).

Checked on a 4-core CPU with `smolvla-libero-gguf`: about 3.5–4.5 s per 50-step chunk with
two images. Details: [`notes/2026-12-27_vla_cpp_adapter.md`](../notes/2026-12-27_vla_cpp_adapter.md).
