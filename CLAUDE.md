# PictionaryGuesser – interface and implementations

## Purpose

`PictionaryGuesser` (`models/pictionary_guesser.py`) is the abstract base class (C4) shared by every model in the project. The experiment code, the evaluator and the demo only use its methods, so they never need to know which model they hold. Swapping models means editing a JSON config, not the code.

`models/__init__.py` exports `PictionaryGuesser`, `KnnGuesser` and `NeuralGuesser`.

## Base class

The constructor `__init__(classes)` stores the list of class names in `self._classes`. It is used to map class indices back to words.

### Abstract methods (each subclass implements them)

| Method                                | Role                                                                                                                                                                       |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fit(X_train, y_train, X_val, y_val)` | Trains the model. Same signature for all models; `X_val`/`y_val` are optional (`None`). `X`: float tensor (N, 28, 28) of 0/1 drawings; `y`: tensor (N,) of class indices. |
| `predict_proba(drawings)`             | Returns a (N, n_classes) tensor with a score per class. Every other method builds on it.                                                                                   |
| `save(path)` / `load(path)`           | Stores and restores the trained model, so the demo runs without retraining. `load` returns `self`.                                                                         |

### Concrete methods (inherited, built on `predict_proba`)

| Method                                                   | Role                                                                                                                                                                                                                                           |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predict(drawings)`                                      | Argmax of `predict_proba`, returned as a list of words (one per drawing).                                                                                                                                                                      |
| `score(X_test, y_test)`                                  | Overall accuracy (float).                                                                                                                                                                                                                      |
| `top_guesses(drawing, n=3)`                              | For a single (28, 28) drawing, returns `{word: probability}` for the n best classes. Used for the demo's top 3 and for confidence-based early guessing.                                                                                         |
| `score_dict(X_test, y_test, X_completeness, group_size=10)` | Accuracy by completion level. `X_completeness` holds fractions (0.1, 0.2, …), which are converted to percentages and grouped into buckets `(0, g], (g, 2g], …` keyed by their upper bound (10, 20, …, 100). It also contains a `"total"` key with the overall accuracy. |

Hyperparameters (k, learning rate, epochs, batch size…) are passed to each class's constructor from the JSON config, not to these methods.

## Implementation 1 – KnnGuesser (baseline)

`models/knn_guesser.py` — `KnnGuesser(classes, k=5, batch_size=512)`

- **fit**: flattens each 28×28 drawing into a vector of 784 values and stores the vectors (`self._X`, (N, 784)) and labels (`self._y`). If `X_val`/`y_val` are given, they are **concatenated to the training set** and stored too. So choose k beforehand: fit on train only and score on val for each candidate k, then fit the final model on train + val.
- **predict_proba**: processes the queries in batches of `batch_size`. For each batch it computes the distances to every stored vector (`torch.cdist`) and takes the k nearest (`torch.topk(..., largest=False)`). The score of a class is the share of the k neighbours that have that label (`torch.bincount(...) / k`).
- **save / load**: one `torch.save` dict holding `X`, `y`, `k` and `classes`. `load` uses `map_location="cpu"`.

## Implementation 2 – NeuralGuesser

`models/neural_guesser.py` — `NeuralGuesser(network, classes, lr=1e-3, epochs=10, batch_size=128)`

- Holds any PyTorch `nn.Module` as `self._net` and moves it to `cuda` if available, otherwise `cpu` (`self._device`). The networks only define their layers and `forward`. They are in `neural_networks/cnn.py` (`TinyCNN`, `MediumCNN`, `BigCNN`, `BigCNNDropout`, `GiantCNN`). `BigCNNDropout(num_classes, conv_dropout=0.1, fc_dropout=0.5)` is `BigCNN` with `Dropout2d` after each conv block and `Dropout` before the classifier.
- It sets `self._classes` itself and does not call `super().__init__`.
- **history** (property): `{"train_loss": [...], "val_loss": [...], "val_acc": [...]}`, one entry per epoch, read by the loss-curve plots (C5).
- **fit**: the training loop, written once for every network:
  - `_loader` wraps `X`/`y` in a `TensorDataset` + `DataLoader`, adding the channel dimension → (N, 1, 28, 28). The training loader is shuffled, the validation loader is not.
  - Adam (`lr`) + `CrossEntropyLoss`
  - each epoch: a training pass, then a validation pass. It logs train loss, val loss and val accuracy to `history` and prints them.
  - keeps a deep copy of the best `state_dict` (by validation accuracy) and reloads it at the end
  - without validation data, it only trains and logs `train_loss`, with no checkpointing (the model from the last epoch is kept)
  - returns `self`
- **predict_proba**: eval mode + `no_grad`, batched by `batch_size`, returns the softmax of the network's output on the CPU. `predict` is inherited (argmax).
- **save / load**: `torch.save` dict holding `state_dict` and `classes`. `load` restores both onto `self._device` and switches to eval mode. The network passed to the constructor must have the same architecture as the saved one.
- A new architecture = a new `nn.Module` and a new JSON config. The training loop is unchanged.

## Outside the interface

- **Evaluator**: accuracy overall and by completion level (10%–100%), and the error analysis. Overall and per-level accuracy are provided by `score` / `score_dict` on the base class. It only relies on `predict_proba` (directly or through those methods), so it works for every guesser.
- **Data class**: loading, the split, selecting which completion levels go into training (all levels vs 100% only — the twist), and augmentation, which is precomputed once before training. Returns `X`, `y` tensors, plus the completeness of each drawing for `score_dict`.
- **main**: reads the config, builds the objects and calls them. It contains no logic.
- **Config models** (`experiment.py`): each entry of the config's `"models"` list is `{"type", "name", "params", "network_params"}`. `type` is `"knn"` or a key of `NETWORKS`. `name` (defaults to `type`, must be unique) labels the CSVs, plots and `.pt` files. `params` go to the guesser's constructor (`k`, `lr`, `epochs`, `batch_size`), `network_params` to the network's (e.g. `fc_dropout`). `build_model` builds a fresh model per seed, and every entry is built once as a dry run before training, so a wrong argument fails immediately. The config is copied to `results/exp_*/config.json`.
