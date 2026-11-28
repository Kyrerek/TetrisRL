"""Sieci wartosci V(plansza po ustawieniu) - wspolne wagi dla wszystkich kandydatow."""
import torch
import torch.nn as nn


class ValueMLP(nn.Module):
    def __init__(self, d_vec, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_vec, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, vec, grid=None):
        return self.net(vec).squeeze(-1)


class ValueCNN(nn.Module):
    """CNN na planszy po ustawieniu (1xHxW) + wektor cech (wysokosci, dziury, klocki...)."""

    def __init__(self, d_vec, height=20, width=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 1, height, width)).shape[1]
        self.img = nn.Sequential(nn.Linear(n, 128), nn.ReLU())
        self.vec = nn.Sequential(nn.Linear(d_vec, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + 64, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, vec, grid):
        x = self.img(self.conv(grid.unsqueeze(1)))
        return self.head(torch.cat([x, self.vec(vec)], dim=1)).squeeze(-1)


def make_model(arch, d_vec, height=20, width=10):
    if arch == "mlp":
        return ValueMLP(d_vec)
    if arch == "cnn":
        return ValueCNN(d_vec, height, width)
    raise ValueError(arch)
