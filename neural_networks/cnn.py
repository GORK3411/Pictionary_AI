import torch.nn as nn


class TinyCNN(nn.Module):
    """1 conv block."""

    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1×28×28 → 8×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 8×14×14
            nn.Flatten(),
            nn.Linear(8 * 14 * 14, num_classes),
        )

    def forward(self, x):
        return self.net(x)          # raw logits (no softmax)


class MediumCNN(nn.Module):
    """2 conv blocks."""

    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1×28×28 → 8×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 8×14×14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # → 16×14×14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 16×7×7
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class BigCNN(nn.Module):
    """3 conv blocks."""

    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1×28×28 → 8×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 8×14×14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # → 16×14×14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 16×7×7
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # → 32×7×7
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 32×3×3 (7/2 rounds down)
            nn.Flatten(),
            nn.Linear(32 * 3 * 3, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class BigCNNDropout(nn.Module):
    """3 conv blocks, like BigCNN, with dropout after each block and before the classifier."""

    def __init__(self, num_classes, conv_dropout=0.1, fc_dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1×28×28 → 8×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 8×14×14
            nn.Dropout2d(conv_dropout),                  # drops whole feature maps
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # → 16×14×14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 16×7×7
            nn.Dropout2d(conv_dropout),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # → 32×7×7
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 32×3×3 (7/2 rounds down)
            nn.Dropout2d(conv_dropout),
            nn.Flatten(),
            nn.Dropout(fc_dropout),                      # drops individual features
            nn.Linear(32 * 3 * 3, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class GiantCNN(nn.Module):
    """4 conv blocks."""

    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1×28×28 → 8×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 8×14×14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # → 16×14×14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 16×7×7
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # → 32×7×7
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 32×3×3
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # → 64×3×3
            nn.ReLU(),
            nn.MaxPool2d(2),                             # → 64×1×1
            nn.Flatten(),
            nn.Linear(64 * 1 * 1, num_classes),
        )

    def forward(self, x):
        return self.net(x)
