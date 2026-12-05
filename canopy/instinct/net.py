"""CoordConv CNN + state MLP for Instinct BC — ego camera + state → path + drive."""

from __future__ import annotations

import torch
import torch.nn as nn

from canopy.instinct.learned import DOT_DIM, DRIVE_LABELS, IMG_H, IMG_W, N_DOTS, STATE_DIM


class InstinctNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Fixed ego-frame pixel coordinate grids in [-1, 1]:
        # u: -1 (left) .. +1 (right), v: -1 (far ahead) .. +1 (behind).
        # Gives the CNN direct metric awareness of track edges, apexes, and rivals.
        ys = torch.linspace(-1.0, 1.0, IMG_H).view(1, 1, IMG_H, 1).expand(1, 1, IMG_H, IMG_W)
        xs = torch.linspace(-1.0, 1.0, IMG_W).view(1, 1, 1, IMG_W).expand(1, 1, IMG_H, IMG_W)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.cnn = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=5, stride=2, padding=2),   # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.ReLU(inplace=True),
        )
        self.cnn_proj = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
        )
        self.state_mlp = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 192),
            nn.ReLU(inplace=True),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, N_DOTS * DOT_DIM + len(DRIVE_LABELS)),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # image: B,3,H,W  state: B,STATE_DIM (vx, omega, ranges, far direction hint)
        coords = self.coord_grid.expand(image.size(0), -1, -1, -1)
        vis = torch.cat([image, coords], dim=1)
        feat = self.cnn_proj(self.cnn(vis).flatten(1))
        sfeat = self.state_mlp(state)
        x = torch.cat([feat, sfeat], dim=1)
        out = self.head(x)
        path = out[:, : N_DOTS * DOT_DIM]
        drive = out[:, N_DOTS * DOT_DIM :]
        return path, drive


def export_onnx(model: InstinctNet, path: str) -> None:
    model = model.to("cpu").eval()
    dummy_img = torch.zeros(1, 3, IMG_H, IMG_W)
    dummy_state = torch.zeros(1, STATE_DIM)
    torch.onnx.export(
        model,
        (dummy_img, dummy_state),
        path,
        input_names=["image", "state"],
        output_names=["path", "drive_logits"],
        dynamic_axes=None,
        opset_version=18,
    )
