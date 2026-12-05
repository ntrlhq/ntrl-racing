"""Tiny CNN for Instinct BC — image + (vx, omega) → path + drive."""

from __future__ import annotations

import torch
import torch.nn as nn

from canopy.instinct.learned import DOT_DIM, DRIVE_LABELS, IMG_H, IMG_W, N_DOTS, STATE_DIM


class InstinctNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.cnn_proj = nn.Sequential(
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
        )
        self.state_mlp = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, N_DOTS * DOT_DIM + len(DRIVE_LABELS)),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # image: B,3,H,W  state: B,STATE_DIM (vx, omega, ranges, goal); image may be zeros (headless training)
        feat = self.cnn_proj(self.cnn(image).flatten(1))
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
