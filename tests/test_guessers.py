import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models import KnnGuesser

CLASSES = ["cat", "dog"]
X = torch.cat([torch.zeros(5, 28, 28), torch.ones(5, 28, 28)])
y = torch.tensor([0] * 5 + [1] * 5)


def test_knn_predicts_words():
    knn = KnnGuesser(CLASSES, k=3)
    knn.fit(X, y)
    assert knn.predict(X[[0, 9]]) == ["cat", "dog"]
    assert knn.score(X, y) == 1.0


def test_save_load_roundtrip(tmp_path):
    knn = KnnGuesser(CLASSES, k=3)
    knn.fit(X, y)
    knn.save(tmp_path / "knn.pt")
    loaded = KnnGuesser(CLASSES).load(tmp_path / "knn.pt")
    assert torch.equal(loaded.predict_proba(X), knn.predict_proba(X))


def test_score_dict_buckets():
    knn = KnnGuesser(CLASSES, k=3)
    knn.fit(X, y)
    completeness = [0.1] * 5 + [1.0] * 5
    res = knn.score_dict(X, y, completeness)
    assert set(res) == {10, 100, "total"}
    assert res["total"] == 1.0
