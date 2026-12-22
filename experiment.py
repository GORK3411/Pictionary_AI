"""Main experiment: same logic as test.ipynb, driven by a JSON configuration.

Usage:
    python experiment.py configs/main_config.json

Config keys:
    split_directory   folder holding train.pt, val.pt and test.pt
    completeness      minimum completeness kept by QuickDrawDataSet (0 keeps every drawing)
    seeds             list of seeds, the whole experiment is run once per seed
    models            list of models to train and compare, one object per model:
                          type            "knn" or a key of NETWORKS (TinyCNN, BigCNNDropout...)
                          name            label in the CSVs, plots and .pt files (optional, defaults to type, must be unique)
                          params          keyword arguments of the guesser: k, batch_size for knn;
                                          lr, epochs, batch_size for a CNN (optional)
                          network_params  keyword arguments of the network, e.g. fc_dropout (optional, CNNs only)
                      a plain string such as "BigCNN" is shorthand for {"type": "BigCNN"}
"""
import os
import csv
import json
import argparse
import statistics
from datetime import datetime

import torch
import matplotlib.pyplot as plt

from quick_draw_dataset import QuickDrawDataSet
from models import PictionaryGuesser, KnnGuesser, NeuralGuesser
from neural_networks import TinyCNN, MediumCNN, BigCNN, BigCNNDropout, GiantCNN

# the network "type"s allowed in the config, each mapped to its class ("knn" has no network, see build_model)
NETWORKS = {
    "TinyCNN": TinyCNN,
    "MediumCNN": MediumCNN,
    "BigCNN": BigCNN,
    "BigCNNDropout": BigCNNDropout,
    "GiantCNN": GiantCNN,
}
MODEL_TYPES = ["knn"] + list(NETWORKS)


def normalize_spec(entry):
    """Turn one entry of the config's "models" list into a full spec dict.

    A plain string such as "BigCNN" is shorthand for {"type": "BigCNN"}.
    Missing keys get their defaults: name = type, params = {}, network_params = {}.
    """
    if isinstance(entry, str):
        entry = {"type": entry}
    if "type" not in entry:
        raise ValueError(f"model entry {entry} has no 'type', choose from {MODEL_TYPES}")
    return {
        "type": entry["type"],
        "name": entry.get("name", entry["type"]),
        "params": entry.get("params", {}),                  # guesser arguments (k, lr, epochs, batch_size...)
        "network_params": entry.get("network_params", {}),  # network arguments (conv_dropout, fc_dropout...)
    }


def build_model(spec, classes) -> PictionaryGuesser:
    """Build a fresh, untrained model from a normalized spec (called once per seed, so each seed gets new weights)."""
    model_type = spec["type"]
    if model_type == "knn":
        if spec["network_params"]:
            raise ValueError(f"model '{spec['name']}': knn has no network, remove its network_params")
        return KnnGuesser(classes, **spec["params"])
    if model_type in NETWORKS:
        network = NETWORKS[model_type](len(classes), **spec["network_params"])
        return NeuralGuesser(network, classes, **spec["params"])
    raise ValueError(f"model '{spec['name']}': unknown type '{model_type}', choose from {MODEL_TYPES}")

# one fixed color per model, so a model keeps the same color in every graph
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _neural_histories(models, model_names):
    """(name, history) for every model that has a training history (skips KNN and loaded models)."""
    out = []
    for m, name in zip(models, model_names):
        if isinstance(m, NeuralGuesser) and m.history["train_loss"]:
            out.append((name, m.history))
    return out


def save_models_history_csv(models: list[NeuralGuesser], model_names, save_dir):
    """One row per (model, epoch): train loss, val loss and val accuracy."""
    csv_path = os.path.join(save_dir, "history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "epoch", "train_loss", "val_loss", "val_acc"])
        for name, h in _neural_histories(models, model_names):
            for e in range(len(h["train_loss"])):
                writer.writerow([
                    name,
                    e + 1,
                    h["train_loss"][e],
                    h["val_loss"][e] if e < len(h["val_loss"]) else "",   # empty when trained without val
                    h["val_acc"][e] if e < len(h["val_acc"]) else "",
                ])
    print("saved to", csv_path)


def save_models_history_png(models: list[NeuralGuesser], model_names, save_dir):
    """Two graphs: train + val loss of every model, and val accuracy of every model."""
    histories = _neural_histories(models, model_names)

    # graph 1: loss (color = model, solid = train, dashed = validation)
    fig, ax = plt.subplots(figsize=(9, 5))
    for (name, h), color in zip(histories, MODEL_COLORS):
        epochs = range(1, len(h["train_loss"]) + 1)
        ax.plot(epochs, h["train_loss"], color=color, linestyle="-", marker="o", markersize=4, label=f"{name} train")
        if h["val_loss"]:
            ax.plot(epochs, h["val_loss"], color=color, linestyle="--", marker="o", markersize=4, label=f"{name} val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Training (solid) and validation (dashed) loss")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    loss_path = os.path.join(save_dir, "loss.png")
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)      # a script has no inline display: plt.show() would block until the window is closed
    print("saved to", loss_path)

    # graph 2: validation accuracy
    fig, ax = plt.subplots(figsize=(9, 5))
    for (name, h), color in zip(histories, MODEL_COLORS):
        if h["val_acc"]:
            epochs = range(1, len(h["val_acc"]) + 1)
            ax.plot(epochs, h["val_acc"], color=color, marker="o", markersize=4, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Validation accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    acc_path = os.path.join(save_dir, "accuracy.png")
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    print("saved to", acc_path)


def save_stat_csv(experiminent_path, file_name, stat, min_values, all_dicts, model_names, levels):
    """One row per completion level, one column per model, holding stat(accuracy over the seeds) in %."""
    path = os.path.join(experiminent_path, file_name)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["completeness"] + model_names)
        for level in levels:
            row = [level]
            for m in range(len(model_names)):
                # accuracy of model m at this level, for every seed that has drawings at this level
                values = [dicts[m][level] * 100 for dicts in all_dicts if level in dicts[m]]
                row.append(round(stat(values), 2) if len(values) >= min_values else "")
            writer.writerow(row)
    print("saved to", path)


def run_experiment(config):
    min_completeness = config["completeness"]
    split_path = config["split_directory"]
    seeds = config["seeds"]
    specs = [normalize_spec(entry) for entry in config["models"]]
    model_names = [s["name"] for s in specs]

    # names are used as CSV columns and .pt file names, so two models cannot share one
    duplicates = sorted({n for n in model_names if model_names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate model name(s) in config: {duplicates}, give each entry its own 'name'")

    # dry run: build every model once (cheap, no training), so an unknown type or a misspelled
    # argument fails now instead of after the earlier models have trained
    for s in specs:
        build_model(s, ["dummy_class_a", "dummy_class_b"])

    #load dataset
    train_set = QuickDrawDataSet(os.path.join(split_path, "train.pt"), min_completeness)
    val_set = QuickDrawDataSet(os.path.join(split_path, "val.pt"), min_completeness)
    test_set = QuickDrawDataSet(os.path.join(split_path, "test.pt"), min_completeness)

    X_train = train_set.images
    y_train = train_set.labels
    X_val = val_set.images
    y_val = val_set.labels

    X_test = test_set.images
    y_test = test_set.labels
    X_completeness = test_set.completness

    print(X_train.shape, X_val.shape, X_test.shape)

    experiminent_path = os.path.join("results", f"exp_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    seeds_path = os.path.join(experiminent_path, "seeds")
    os.makedirs(seeds_path, exist_ok=True)

    # keep the config next to the results, so each experiment folder records its hyperparameters
    config_copy_path = os.path.join(experiminent_path, "config.json")
    with open(config_copy_path, "w") as f:
        json.dump(config, f, indent=2)
    print("saved to", config_copy_path)

    all_seed_path = []
    all_dicts = []      # one entry per seed: the list of score_dicts of every model (fractions, not rounded)
    for seed in seeds:
        cur_seed_path = os.path.join(seeds_path, f"seed{str(seed)}")
        all_seed_path.append(cur_seed_path)
        os.makedirs(cur_seed_path, exist_ok=True)

        #create the models listed in the config, with the seed
        torch.manual_seed(seed)
        models : list[PictionaryGuesser] = [build_model(s, train_set.classes) for s in specs]

        #train and save
        models_path = os.path.join(cur_seed_path, "models")
        os.makedirs(models_path, exist_ok=True)
        for m, name in zip(models, model_names):
            path = os.path.join(models_path, f"{name}.pt")
            print(name)
            m.fit(X_train, y_train, X_val, y_val)
            m.save(path)

        # save score_dicts
        dicts = []
        for m in models:
            dicts.append(m.score_dict(X_test, y_test, X_completeness))
        all_dicts.append(dicts)

        csv_path = os.path.join(cur_seed_path, "grouped_scores.csv")

        # numeric completeness buckets in order, then the "total" row last
        # (sorting ints and the "total" string together would raise a TypeError)
        all_buckets = sorted({b for g in dicts for b in g if b != "total"}) + ["total"]

        # one row per completeness bucket, one column per model
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["completeness"] + model_names)
            for b in all_buckets:
                writer.writerow([b] + [g.get(b, "") for g in dicts])

        print("saved to", csv_path)

        # save score_dicts as percentage
        csv_percentage_path = os.path.join(cur_seed_path, "grouped_scores_percentage.csv")
        # one row per completeness bucket, one column per model
        # multiply before rounding (avoids 56.00000000000001), empty cell when a model has no such bucket
        with open(csv_percentage_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["completeness"] + model_names)
            for b in all_buckets:
                writer.writerow([b] + [round(g[b] * 100, 2) if b in g else "" for g in dicts])

        print("saved to", csv_percentage_path)

        save_models_history_csv(models, model_names, cur_seed_path)

        save_models_history_png(models, model_names, cur_seed_path)

        # pick the best model on the VALIDATION set (C6: the test set is only used to report results).
        # max(val_acc) is the accuracy of the checkpoint that fit() reloaded at the end.
        # KNN is left out: its fit() stores X_val with the training data, so its val score is not fair.
        best_model_index = None
        best_val_acc = -1.0
        for i, m in enumerate(models):
            if isinstance(m, NeuralGuesser) and m.history["val_acc"]:
                val_acc = max(m.history["val_acc"])
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_index = i

        # save the wrong predictions of the best model
        best_model = models[best_model_index]
        best_model_name = model_names[best_model_index]
        print(f"best model on validation: {best_model_name} (val acc {best_val_acc:.3f})")
        classes = test_set.classes

        probs = best_model.predict_proba(X_test)
        confidence, predicted = probs.max(dim=1)
        wrong = (predicted != y_test).nonzero().squeeze(1)   # indices of the wrong test drawings
        print(f"{best_model_name}: {len(wrong)} wrong predictions out of {len(y_test)} ({len(wrong) / len(y_test):.1%})")

        # top 3 guesses of each wrong drawing, to see if the true class was close
        top3_p, top3_idx = probs[wrong].topk(3, dim=1)

        # one row per wrong prediction; test_index gives the drawing back with X_test[test_index]
        wrong_csv_path = os.path.join(cur_seed_path, f"{best_model_name}_wrong_predictions.csv")
        with open(wrong_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["test_index", "true", "predicted", "confidence", "completeness", "top3"])
            for row, i in enumerate(wrong.tolist()):
                top3 = "; ".join(f"{classes[c]}: {p:.2f}"
                                 for c, p in zip(top3_idx[row].tolist(), top3_p[row].tolist()))
                writer.writerow([
                    i,
                    classes[y_test[i].item()],
                    classes[predicted[i].item()],
                    round(confidence[i].item(), 4),
                    round(X_completeness[i].item(), 2),
                    top3,
                ])

        print("saved to", wrong_csv_path)

    # mean and standard deviation over the seeds, computed from the raw score_dicts (no rounding before the stats)
    # all_dicts[s][m] is the score_dict of model m for seed s: {10: acc, 20: acc, ..., "total": acc}
    levels = sorted({b for dicts in all_dicts for g in dicts for b in g if b != "total"}) + ["total"]

    # statistics.stdev is the sample standard deviation (divides by n - 1), it needs at least 2 seeds
    save_stat_csv(experiminent_path, "mean_scores_percentage.csv", statistics.mean, 1, all_dicts, model_names, levels)
    save_stat_csv(experiminent_path, "std_scores_percentage.csv", statistics.stdev, 2, all_dicts, model_names, levels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the main experiment from a JSON configuration.")
    parser.add_argument("config", help="path to the JSON config, e.g. configs/main_config.json")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    run_experiment(config)
