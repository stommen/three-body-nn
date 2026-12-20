"""The two network architectures.

Both map the same input sequence, (t/T, x2, y2) at each of the n_times grid
points, to the 8 numbers of bodies 1 and 2 at those times. Both therefore see
exactly the same information; they differ only in how they use it.

DenseMLP  - treats every time point independently: state(t) = f(t, x2, y2).
            This is the Breen et al. / TIF285 design (10 hidden layers of 128).
LSTMNet   - reads the time points in order and carries a hidden state forward,
            so the output at t can depend on what it "computed" at earlier times.
"""

import torch
from torch import nn


class DenseMLP(nn.Module):
    def __init__(self, n_in=3, n_out=8, width=128, depth=10):
        super().__init__()
        layers, size = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        layers.append(nn.Linear(size, n_out))  # linear output: no squashing
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, n_times, 3). nn.Linear acts on the last axis, so every time
        # point is pushed through the same network independently.
        return self.net(x)


class LSTMNet(nn.Module):
    def __init__(self, n_in=3, n_out=8, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        # x: (batch, n_times, 3) -> hidden states (batch, n_times, hidden)
        h, _ = self.lstm(x)
        return self.head(h)


MODELS = {"mlp": DenseMLP, "lstm": LSTMNet}


def build_model(name):
    return MODELS[name]()


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())
