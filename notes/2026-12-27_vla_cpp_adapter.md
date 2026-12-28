# vla.cpp アダプタ (2026-12-27)

## 結論

- `vla_cpp` アダプタで、同じマシンの `vla-server` (vla.cpp) から SmolVLA の行動を受け取れる。
  ロボット側に PyTorch / LeRobot は不要。
- PyTorch 版と行動が一致することを公開モデルで確認 (2026-12-28、下の表)。
  **自前の 20k チェックポイントではまだ**。

## 確認済み事実 (CPU 4 cores, vla.cpp `ed9d038e`, `vrfai/smolvla-libero-gguf`)

- 公式クライアント (`eval/client/vla_cpp_client.py`) と同じ観測 (480x640 と 256x256 の画像) を渡した比較:
  トークンと状態は完全一致、画素の差は最大 1.8e-7。
- ノイズを固定した行動の差は最大 0.016。対照として公式クライアントの画素を float32 の 1 ulp
  だけ動かすと最大 0.29 動く。同じリクエストの再送は差 0。
- 遅延: 画像 2 枚、50 ステップで 3.5〜4.5 秒 (5 回)。
- ROS2 (Jazzy): `vla_smoke_input_node` → `vla_runtime_node` (`async_chunks`, 10 Hz, 画像 1 枚) で
  30 秒に 224 アクション、7.80 Hz、最大の空き 1.00 秒。推論が約 30 tick で 50 ステップの
  半分を超えるため、途切れの警告が出る。状態は 7 次元のダミーなので配線の確認のみ。

## PyTorch 版との行動の比較 (2026-12-28, 同じ観測・同じノイズ)

差は行動の標準偏差を 1 とした値。LIBERO はモデルの統計、SO-100 は比較したフレームから計算。

| モデル | 比較 | 平均 | p99 | 最大 |
|---|---|---|---|---|
| `HuggingFaceVLA/smolvla_libero` (8 フレーム x ノイズ 2 種) | vla.cpp と PyTorch | 0.007 | 0.030 | 1.97 |
| 同上 | PyTorch の float32 と既定 (bf16 混在) | 0.007 | 0.028 | 1.98 |
| 同上 | PyTorch、ノイズだけ変更 | 0.33 | 2.01 | 3.21 |
| `smolvla_base` + SO-100 の統計 (8 フレーム) | vla.cpp と PyTorch | 0.011 | 0.080 | 0.10 |
| 同上 | PyTorch、ノイズだけ変更 | 0.38 | 1.49 | 2.00 |

- 差はノイズによる揺れの約 1/40。LIBERO の最大 1.97 は 1 フレームに集中し、PyTorch の精度を
  変えただけでも同じ大きさの差が出る。
- 2 つ目は変換と配線の確認用。微調整した重みではないので、行動の良し悪しは測っていない。
- `smolvla_base` はそのままでは変換できない (SO-100 用の `observation.state` の統計が無い)。
- 手順は `scripts/compare_smolvla_backends.py`。

速度 (LIBERO, CPU 4 コア, AMX あり, 1 チャンクの中央値): PyTorch 1.1 秒、vla.cpp 2.7 秒。
PyTorch は AMX の bf16 が効いている。oneDNN を AVX2 に制限すると 11.2 秒、さらに float32 に
すると 2.1 秒。vla.cpp は同じ制限で測っていない。**ロボットの実機で測るまで、どちらが速いとは
言えない。** AMX の無い CPU で PyTorch 版を使うなら float32 を試す価値がある。

## 注意

- サーバーは既定で毎回乱数ノイズを使う。PyTorch 版との比較ではノイズを固定し、上の
  1 ulp の揺れを基準に差を判断する。アダプタはまだノイズを送れない。
- `vla-server` の既定の待ち受けは `tcp://*:5555` で認証なし。`--bind tcp://127.0.0.1:5555` を付ける。
- `tokenizers` 1.0 で `encode` が `compile()` の戻り値に移った。0.23.3 と 1.0.1 の両方で確認。

## 既知の警告

- SmolVLA では `vla-server` の起動時に `image view is 224x224, expected 512x512` と
  `warmup predict failed` が出る。ウォームアップ用の合成画像が 224x224 固定のためで、サーバーは
  そのまま使える。CPU では最初のリクエストも遅くならなかった (GPU は未測定)。
- `--warmup 0` を付けるとウォームアップを省き、警告も出ない。
