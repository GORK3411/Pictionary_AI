import copy
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from .pictionary_guesser import PictionaryGuesser

class NeuralGuesser(PictionaryGuesser):
    def __init__(self, network : nn.Module, classes, lr=1e-3, epochs=10, batch_size=128):
        self._net = network
        self._classes = classes
        self._lr, self._epochs, self._batch_size = lr, epochs, batch_size
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net.to(self._device)
        self._history = {"train_loss": [], "val_loss": [], "val_acc": []}

    @property
    def history(self):          # read by the loss-curve plots (C5)
        return self._history

    def _loader(self, X, y, shuffle):
        ds = TensorDataset(X.unsqueeze(1).float(), y.long())   # (N,1,28,28) for Conv2d
        return DataLoader(ds, batch_size=self._batch_size, shuffle=shuffle)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        train_dataloader = self._loader(X_train, y_train, shuffle=True)
        has_val = X_val is not None and y_val is not None
        val_dataloader = self._loader(X_val, y_val, shuffle=False) if has_val else None
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.Adam(self._net.parameters(), lr=self._lr)
        best_acc, best_state = -1.0, None

        for epoch in range(self._epochs):
            # --- training pass ---
            self._net.train()
            total = 0.0
            for x_batch, y_batch in train_dataloader:
                x_batch, y_batch = x_batch.to(self._device), y_batch.to(self._device)
                opt.zero_grad()
                loss = loss_fn(self._net(x_batch), y_batch)
                loss.backward()
                opt.step()
                total += loss.item() * len(x_batch)
            train_loss = total / len(train_dataloader.dataset)
            self._history["train_loss"].append(train_loss)

            if not has_val:     # no validation data: keep training, no checkpointing
                print(f"epoch {epoch+1}: train {train_loss:.3f}")
                continue

            # --- validation pass ---
            self._net.eval()
            total, correct = 0.0, 0
            with torch.no_grad():
                for x_batch, y_batch in val_dataloader:
                    x_batch, y_batch = x_batch.to(self._device), y_batch.to(self._device)
                    out = self._net(x_batch)
                    total += loss_fn(out, y_batch).item() * len(x_batch)
                    correct += (out.argmax(1) == y_batch).sum().item()
            val_loss = total / len(val_dataloader.dataset)
            val_acc = correct / len(val_dataloader.dataset)

            # --- logging + best checkpoint ---
            self._history["val_loss"].append(val_loss)
            self._history["val_acc"].append(val_acc)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = copy.deepcopy(self._net.state_dict())
            print(f"epoch {epoch+1}: train {train_loss:.3f} | val {val_loss:.3f} | acc {val_acc:.3f}")

        if best_state is not None:      # None when there was no validation data
            self._net.load_state_dict(best_state)
        return self

    def predict_proba(self, drawings : torch.Tensor):
        drawings_tmp = drawings.unsqueeze(1).float()
        drawings_tmp = drawings_tmp.to(self._device)
        predictions = []
        with torch.no_grad():
            self._net.eval()
            for i in range(0,len(drawings_tmp),self._batch_size):
                batch = drawings_tmp[i : i + self._batch_size]
                output = self._net(batch)
                output = torch.softmax(output,1)
                output = output.cpu()
                predictions.append(output)
        return torch.cat(predictions,0)

    def save(self, path):
        torch.save({
            "state_dict": self._net.state_dict(),
            "classes": self._classes,          # so predict() can map indices back to words
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self._device)
        self._net.load_state_dict(checkpoint["state_dict"])
        self._classes = checkpoint["classes"]
        self._net.eval()
        return self

        
        