# Adapted from https://github.com/NHirose/OmniVLA, inference/model_omnivla_edge.py.
#
# MIT License
#
# Original Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang.
# Modifications Copyright (c) 2025 Noriaki Hirose, Catherine Glossop, Dhruv Shah, Sergey Levine
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge, publish, distribute,
# sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or
# substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
# NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
# OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""The part of OmniVLA-edge that a language goal uses.

The full model also takes a goal pose, a goal image and satellite images. With a language goal it
masks their tokens, so their encoders are left out here. The attribute names are those of the
checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from efficientnet_pytorch import EfficientNet
from torch import Tensor, nn
from torch.nn import functional

WIDTH = 1024
TEXT_WIDTH = 512  # CLIP ViT-B/32
CONTEXT = 6
TOKENS = CONTEXT + 4  # then goal pose, satellite, goal image, language
LANGUAGE_ONLY = 7.0  # the number of this mode in the original code
WAYPOINTS = 8
FILM_BLOCKS, FILM_CHANNELS = 8, 128


def _conv(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, 2, kernel // 2), nn.ReLU(), nn.BatchNorm2d(outputs)
    )


class _Stage(nn.Module):
    def __init__(self, *layers: nn.Module) -> None:
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        result: Tensor = self.layers(x)
        return result


class _FiLMBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(FILM_CHANNELS + 2, FILM_CHANNELS, 1)
        self.conv2 = nn.Conv2d(FILM_CHANNELS, FILM_CHANNELS, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(FILM_CHANNELS)

    def forward(self, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        x = functional.relu(self.conv1(x))
        y = self.norm2(self.conv2(x)) * scale[:, :, None, None] + shift[:, :, None, None]
        return x + functional.relu(y)


class _FiLM(nn.Module):
    """Features of the current image, modulated by the instruction."""

    def __init__(self) -> None:
        super().__init__()
        self.film_param_generator = nn.Linear(TEXT_WIDTH, 2 * FILM_BLOCKS * FILM_CHANNELS)
        self.initial_feature_extractor = _Stage(
            _conv(3, 128, 5), _conv(128, 128, 3), _conv(128, 128, 3)
        )
        self.residual_blocks = nn.ModuleList(_FiLMBlock() for _ in range(FILM_BLOCKS))
        self.intermediate_feature_extractor = _Stage(
            _conv(128, 256, 3), _conv(256, 512, 3), _conv(512, 1024, 3), _conv(1024, 1024, 3)
        )

    def forward(self, image: Tensor, text: Tensor) -> Tensor:
        x = self.initial_feature_extractor(image)
        params = self.film_param_generator(text).view(-1, FILM_BLOCKS, 2, FILM_CHANNELS)
        size = x.shape[2]
        line = torch.linspace(-1, 1, size, device=x.device)
        column = line.expand(x.shape[0], 1, size, size)
        row = line.view(size, 1).expand(x.shape[0], 1, size, size)
        for index, block in enumerate(self.residual_blocks):
            x = block(torch.cat([x, column, row], 1), params[:, index, 0], params[:, index, 1])
        features: Tensor = self.intermediate_feature_extractor(x)
        return features


class _PositionalEncoding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("pos_enc", torch.zeros(1, TOKENS, WIDTH))


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.positional_encoding = _PositionalEncoding()
        layer = nn.TransformerEncoderLayer(
            WIDTH, 4, 4 * WIDTH, activation="gelu", batch_first=True, norm_first=True
        )
        self.sa_decoder = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        sizes = [WIDTH + 1, WIDTH, 256, 128, 64, 32]
        self.output_layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )

    def forward(self, context: Tensor, language: Tensor) -> Tensor:
        # The masked tokens take no part in the attention or in the mean, so they are left out.
        used = [*range(CONTEXT), TOKENS - 1]
        x = torch.cat([context, language], 1) + self.positional_encoding.pos_enc[:, used]
        x = self.sa_decoder(x).mean(1)
        x = torch.cat([x, x.new_full((x.shape[0], 1), LANGUAGE_ONLY)], 1)
        for layer in self.output_layers:
            x = functional.relu(layer(x))
        return x


class OmniVLAEdge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.obs_encoder = EfficientNet.from_name("efficientnet-b0", in_channels=3)
        self.compress_obs_enc = nn.Linear(1280, WIDTH)
        self.film_model = _FiLM()
        self.compress_goal_enc_lan = nn.Linear(4096, WIDTH)
        self.decoder = _Decoder()
        self.action_predictor = nn.Sequential(nn.Linear(32, WAYPOINTS * 4))

    def load_checkpoint(self, state: Mapping[str, Any]) -> None:
        """Load the weights that exist here; the checkpoint also has the other goal encoders."""

        own = self.state_dict()
        missing = sorted(set(own) - set(state))
        if missing:
            raise ValueError(f"not an OmniVLA-edge checkpoint: {missing[0]} is missing")
        self.load_state_dict({name: state[name] for name in own})

    def forward(self, context: Tensor, current: Tensor, text: Tensor) -> Tensor:
        """Waypoints ``(8, 4)``: forward, left (in steps of 0.1 m), cos and sin of the heading.

        ``context`` is ``(6, 3, 96, 96)``, oldest first; ``current`` is ``(3, 224, 224)``.
        """

        images = self.obs_encoder.extract_features(context).mean((2, 3))
        tokens = self.compress_obs_enc(images)[None]
        goal = self.compress_goal_enc_lan(self.film_model(current[None], text).flatten(1))
        steps = self.action_predictor(self.decoder(tokens, goal[:, None])).view(WAYPOINTS, 4)
        heading = functional.normalize(steps[:, 2:], dim=-1)
        return torch.cat([steps[:, :2].cumsum(0), heading], 1)
