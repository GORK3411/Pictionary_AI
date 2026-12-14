from .pictionary_guesser import PictionaryGuesser
import torch

class KnnGuesser(PictionaryGuesser):

    def __init__(self,classes,k = 5):
        super().__init__(classes)
        self.k = k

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
        for im in flatten_drawing:
            dists = (self._X - im).norm(dim=1)
            _,indices = torch.topk(dists,self.k,largest=False)
            counts = torch.bincount(self._y[indices], minlength=len(self._classes))
            counts = counts / self.k
            predictions.append(counts)
        return torch.stack(predictions)

    def save(self, path):
        return super().save(path)

    def load(self, path):
        return super().load(path)

    