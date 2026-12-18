import torch
import torch.nn as nn

class TinyCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)  # 1×28×28 → 8×28×28
        self.pool = nn.MaxPool2d(2)                            # → 8×14×14
        self.fc   = nn.Linear(8 * 14 * 14, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.flatten(1)
        return self.fc(x)          # raw logits (no softmax)
