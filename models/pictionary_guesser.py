from abc import ABC, abstractmethod
import torch

class PictionaryGuesser(ABC):

    def __init__(self,classes):
        self._classes = list(classes)
    @abstractmethod
    def fit(self,X_train ,y_train ,X_val:None ,y_val:None):
        pass

    def predict(self, drawings: torch.Tensor):
        probabilities = self.predict_proba(drawings)
        indices = torch.argmax(probabilities,dim=1).tolist()
        res = []
        for i in indices:
            res.append(self._classes[i])
        return res

    @abstractmethod
    def predict_proba(self,drawings):
        pass

    def score(self, X_test, y_test):
        probabilities = self.predict_proba(X_test)
        predicted = torch.argmax(probabilities, dim=1)
        return (predicted == y_test).float().mean().item()

    @abstractmethod
    def save(self,path):
        pass

    @abstractmethod
    def load(self,path):
        pass

    def top_guesses(self, drawing, n=3):
        probs = self.predict_proba(drawing.unsqueeze(0))[0]
        values, idx = probs.topk(n)
        return {self._classes[i]: v for i, v in zip(idx.tolist(), values.tolist())}

    def score_dict(self, X_test, y_test, X_completeness, group_size=10):
        probabilities = self.predict_proba(X_test)
        predicted = torch.argmax(probabilities, dim=1)
        correct = (predicted == torch.as_tensor(y_test)).float()

        # completeness stored as fractions (0.1, 0.2, ...) -> integer percentages (10, 20, ...)
        levels = torch.round(torch.as_tensor(X_completeness, dtype=torch.float32) * 100).long()

        # group into buckets (0, g], (g, 2g], ... keyed by their upper bound
        # e.g. group_size=10: 1..10 -> 10, 11..20 -> 20, ...
        groups = (torch.ceil(levels / group_size) * group_size).long().clamp(min=group_size)

        res = {}
        for group in torch.unique(groups).tolist():
            mask = groups == group
            res[group] = correct[mask].mean().item()

        # overall accuracy over every test drawing
        res["total"] = correct.mean().item()
        return res
