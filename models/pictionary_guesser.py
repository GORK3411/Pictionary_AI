from abc import ABC, abstractmethod
import torch

class PictionaryGuesser(ABC):

    def __init__(self,classes):
        self._classes = list(classes)
    @abstractmethod
    def fit(self,X_train ,y_train ,X_val ,y_val):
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
