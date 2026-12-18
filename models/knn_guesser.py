from .pictionary_guesser import PictionaryGuesser
import torch

class KnnGuesser(PictionaryGuesser):

    def __init__(self,classes,k = 5, batch_size = 512):
        super().__init__(classes)
        self.k = k
        self._batch_size = batch_size

    def fit(self, X_train, y_train, X_val= None, y_val = None):
        if X_val is None or y_val is None:
            X_all = X_train
            y_all = y_train
        else:
            X_all = torch.cat([X_train, X_val], dim=0)   # (N_train + N_val, 28, 28)
            y_all = torch.cat([y_train, y_val], dim=0)   # (N_train + N_val,)
        self._X = X_all.flatten(1)
        self._y = y_all
    
    def predict_proba(self, drawings):
        flatten_drawing = drawings.flatten(1)
        predictions = []
        for start in range(0, len(flatten_drawing), self._batch_size):
            batch = flatten_drawing[start:start + self._batch_size].to(self._X.dtype)  # (B, 784)
            dists = torch.cdist(batch, self._X)                                      # (B, N_train)
            _,indices = torch.topk(dists,self.k,dim=1,largest=False)                 # (B, k)
            neighbour_labels = self._y[indices]                                      # (B, k)
            for labels in neighbour_labels:
                counts = torch.bincount(labels, minlength=len(self._classes))
                counts = counts / self.k
                predictions.append(counts)
        return torch.stack(predictions)

    def save(self, path):
        return super().save(path)

    def load(self, path):
        return super().load(path)

    