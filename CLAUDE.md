# PictionaryGuesser – interface and implementations

## Purpose

`PictionaryGuesser` is the abstract base class (C4) shared by every model in the project. The experiment code, the evaluator and the demo only use these methods, so they never need to know which model they hold. Swapping models means editing a JSON config, not the code.

## Interface (abstract methods)

| Method                                | Role                                                                                                                               |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `fit(X_train, y_train, X_val, y_val)` | Trains the model. Same signature for all models. `X`: float tensor (N, 28, 28) of 0/1 drawings; `y`: tensor (N,) of class indices. |
| `predict(drawings)`                   | Returns one predicted word per drawing.                                                                                            |
| `predict_proba(drawings)`             | Returns a score per class, used for confidence-based early guessing and the top-3 in the demo.                                     |
| `save(path)` / `load(path)`           | Stores and restores the trained model, so the demo runs without retraining.                                                        |
| `name` (property, optional)           | Label for results tables and plots.                                                                                                |

Hyperparameters (k, learning rate, epochs, batch size…) are passed to each class's constructor from the JSON config, not to these methods.

## Implementation 1 – KnnGuesser (baseline)

- **fit**: flattens each 28×28 drawing of `X_train` into a vector of 784 values and stores the vectors and labels (private attributes). `X_val` and `y_val` are not used.
- **predict / predict_proba**: computes the distances to the training vectors (`torch.cdist`), takes the k nearest (`torch.topk`) and does a majority vote. The probability for each class is the share of the k neighbours that voted for it. Queries are processed in batches to limit memory use.
- **save / load**: the stored vectors, the labels and k.
- k is chosen on the validation set.

## Implementation 2 – NeuralGuesser

- Holds any PyTorch `nn.Module` (the network) as a private attribute. The networks (e.g. `PictionaryCNN`) only define their layers and `forward`.
- **fit**: the training loop, written once for every network:
  - wraps `X`/`y` in a `TensorDataset` + `DataLoader` (shuffled for training) internally
  - each epoch: a training pass, then a validation pass
  - keeps the best checkpoint (by validation accuracy) and logs the losses for the loss curves (C5)
  - reloads the best checkpoint at the end
- **predict / predict_proba**: switches to eval mode, then returns the argmax or the softmax of the network's output.
- **save / load**: `torch.save` / `torch.load` of the network's `state_dict`.
- A new architecture = a new `nn.Module` and a new JSON config. The training loop is unchanged.

## Outside the interface

- **Evaluator**: accuracy overall and by completion level (10%–100%), and the error analysis. It calls `predict` and `predict_proba`, so it works for every guesser.
- **Data class**: loading, the split, selecting which completion levels go into training (all levels vs 100% only — the twist), and augmentation, which is precomputed once before training. Returns `X`, `y` tensors.
- **main**: reads the config, builds the objects and calls them. It contains no logic.
