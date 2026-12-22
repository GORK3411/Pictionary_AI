# PictionaryGuesser

## Building the dataset: `etl.py`

`etl.py` downloads Quick Draw drawings and turns each one into a series of partial drawings. Each partial drawing is labelled with how complete it is.

### Usage

```bash
python etl.py [categories_num] [images_per_category]
```

| Argument              | Default | Meaning                                                                   |
| --------------------- | ------- | ------------------------------------------------------------------------- |
| `categories_num`      | `10`    | Number of categories to use (read from `categories/<categories_num>.txt`) |
| `images_per_category` | `1000`  | Number of original drawings to process per category (`inf` = all)         |

Examples:

```bash
python etl.py              # 10 categories, 1000 drawings each
python etl.py 50 100      # 50 categories, 100 drawings each
python etl.py 10 inf       # 10 categories, every drawing
```

### What it does

1. **Extract**: gets the category list from `categories/<categories_num>.txt`, which is created if it doesn't exist. Then it downloads each category's simplified `.ndjson` file from the Quick Draw dataset into `data/raw/`. Files that are already there are skipped.
2. **Transform**: replays each drawing one line segment at a time and saves a copy of the drawing after every segment. Each copy gets a `completeness` value between 0 and 1: the share of the drawing's total pixels drawn so far. The last copy is the full drawing, with completeness `1.0`.
3. **Load**: writes all the records to `data/processed/cleaned_<categories_num>_<images_per_category>.ndjson`. If a file with the same parameters already exists, it is overwritten.

Each line of the output is one record:

```json
{"key_id": "...", "word": "cat", "completeness": 0.42, "drawing": [[[x0, x1, ...], [y0, y1, ...]], ...]}
```

`drawing` uses the same stroke format as the original dataset. One original drawing produces about one record per point, so the output grows quickly. For example, `10 × 10` gives about 3,500 records (about 1 MB).

## Running the main experiment: `experiment.py`

`experiment.py` trains and compares the models listed in a configuration file once per seed. It then reports the mean and standard deviation of their accuracy over the seeds.

### Usage

Run it from the project root, so that the relative paths in the config resolve:

```bash
python experiment.py configs/main_config.json      # KNN baseline and the four CNNs
python experiment.py configs/dropout_config.json   # BigCNN against BigCNNDropout with several dropout rates
```

The script needs `train.pt`, `val.pt` and `test.pt` in the folder given by `split_directory`.

### Configuration

Each experiment is one JSON file in `configs/`. To run a new experiment, write a new JSON file; the code doesn't change.

```json
{
  "split_directory": "data\\split",
  "completeness": 0,
  "seeds": [31, 42, 53],
  "models": [
    { "name": "knn", "type": "knn", "params": { "k": 10 } },
    { "name": "BigCNN", "type": "BigCNN" },
    {
      "name": "BigCNNDropout_c0.1_f0.3",
      "type": "BigCNNDropout",
      "params": { "lr": 0.001, "epochs": 15 },
      "network_params": { "conv_dropout": 0.1, "fc_dropout": 0.3 }
    }
  ]
}
```

| Key               | Meaning                                                                         |
| ----------------- | ------------------------------------------------------------------------------- |
| `split_directory` | Folder holding `train.pt`, `val.pt` and `test.pt`                               |
| `completeness`    | Drawings below this completeness (0 to 1) are dropped; `0` keeps every drawing |
| `seeds`           | One full run (training and evaluation of every model) per seed                  |
| `models`          | The models to train and compare, one entry per model (see below)                |

#### Model entries

Each entry of `models` describes one model:

| Key              | Required | Meaning                                                                                                                  |
| ---------------- | -------- | ------------------------------------------------------------------------------------------------------------------------ |
| `type`           | yes      | Which model to build: `knn`, `TinyCNN`, `MediumCNN`, `BigCNN`, `BigCNNDropout` or `GiantCNN`                             |
| `name`           | no       | Label of the model in the CSV columns, the graphs and the `.pt` file names. Defaults to `type`. Each name must be unique. |
| `params`         | no       | Settings of the model's training (see below). Anything left out keeps its default value.                                 |
| `network_params` | no       | Settings of the network's layers, for the CNNs only. Anything left out keeps its default value.                          |

A plain string is a short form for an entry with only a `type`: `"BigCNN"` is the same as `{ "type": "BigCNN" }`.

The same `type` can appear several times with different settings, as long as each entry has its own `name`. For example, `configs/dropout_config.json` trains `BigCNNDropout` with several dropout rates. A name that describes the settings (`BigCNNDropout_c0.1_f0.3`: conv dropout 0.1, fc dropout 0.3) makes the results easier to read.

Settings accepted in `params`:

| Model type | Setting      | Default | Meaning                                       |
| ---------- | ------------ | ------- | --------------------------------------------- |
| `knn`      | `k`          | `5`     | Number of neighbours that vote                |
| `knn`      | `batch_size` | `512`   | Number of drawings compared at once           |
| any CNN    | `lr`         | `0.001` | Learning rate of Adam                         |
| any CNN    | `epochs`     | `10`    | Number of passes over the training set        |
| any CNN    | `batch_size` | `128`   | Number of drawings per training step          |

Settings accepted in `network_params`:

| Model type      | Setting        | Default | Meaning                                                      |
| --------------- | -------------- | ------- | ------------------------------------------------------------ |
| `BigCNNDropout` | `conv_dropout` | `0.1`   | Share of feature maps dropped after each convolution block   |
| `BigCNNDropout` | `fc_dropout`   | `0.5`   | Share of features dropped before the final linear layer      |

`TinyCNN`, `MediumCNN`, `BigCNN` and `GiantCNN` have no `network_params`.

The script checks the configuration before it loads the data. It stops with an error if a `type` is unknown, if two entries have the same `name`, or if a setting name is misspelled. So a mistake shows up at once, not after the first models have trained. Keep at least one CNN in `models`: the wrong predictions are saved for the best CNN.

#### Adding a new network

1. Write the new `nn.Module` in `neural_networks/cnn.py`. Its constructor takes `num_classes` first, then any setting you want to change from the configuration as a keyword argument with a default value.
2. Export it in `neural_networks/__init__.py`.
3. Add it to the `NETWORKS` dictionary at the top of `experiment.py`. The key is the `type` used in the configuration.

The training loop doesn't change.

### What it does

For each seed:

1. Sets the seed, builds the models listed in `models` and trains them. The CNNs keep their best checkpoint by validation accuracy.
2. Scores every model on the test set, overall and by completion level (10%, 20%, …, 100%).
3. Saves the loss and accuracy curves of the CNNs.
4. Picks the CNN with the best validation accuracy and saves all its wrong predictions on the test set.

After the last seed, it computes the mean and standard deviation of each model's accuracy at each completion level over the seeds.

### Output

Every run writes to a new folder, `results/exp_<date>_<time>/`:

```
results/exp_2026-12-22_14-30-00/
  config.json                       copy of the configuration used for this run
  mean_scores_percentage.csv        mean accuracy (%) over the seeds
  std_scores_percentage.csv         standard deviation (%) over the seeds
  seeds/
    seed31/
      models/<model>.pt             trained models, loadable with load()
      grouped_scores.csv            accuracy by completion level (0 to 1)
      grouped_scores_percentage.csv the same, in %
      history.csv                   train loss, val loss and val accuracy per epoch
      loss.png                      train (solid) and validation (dashed) loss
      accuracy.png                  validation accuracy
      <best model>_wrong_predictions.csv
    seed42/ ...
```

In the score files, each row is a completion level and each column is a model, named by its `name` in the configuration. The last row, `total`, is the overall accuracy. In `<best model>_wrong_predictions.csv`, each row gives the index of the drawing in the test set, the true and predicted words, the model's confidence, the drawing's completeness and its top 3 guesses.

The standard deviation is the sample standard deviation (divided by n − 1). The KNN is deterministic, so its standard deviation is 0.

## Running the demo: `demo/prototype.py`

### Requirements

- The Python packages from `requirements.txt` (`pip install -r requirements.txt`).
- The Chromium browser used by Playwright. Install it once with:

  ```bash
  python -m playwright install chromium
  ```

- The trained model `demo/model.pt` (a `BigCNN` trained on the 10 categories) and the category list `categories/10.txt`. Both are in the repository.

### Usage

From the project root:

```bash
python demo/prototype.py
```

or, equivalently:

```bash
python -m demo.prototype
```

A Chromium window opens on the drawing page. Draw on the canvas; the model's guesses also appear in the terminal. To stop the demo, close the browser window.

## Running the tests: `tests/test_guessers.py`

### Usage

From the project root:

```bash
python -m pytest tests -q
```

The tests need `pytest` and `torch`. They build a tiny fake dataset (5 all-black "cat" drawings and 5 all-white "dog" drawings), so they need no data files and run in a few seconds.

### What each test checks

| Test                        | What it checks                                                                                                                |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `test_knn_predicts_words`   | `KnnGuesser.predict` returns the right words (`"cat"`, `"dog"`) and `score` gives an accuracy of 1.0.                         |
| `test_save_load_roundtrip`  | A model saved with `save` and reloaded with `load` gives the same `predict_proba` output as the original.                     |
| `test_score_dict_buckets`   | `score_dict` puts completeness values 0.1 and 1.0 in the buckets `10` and `100`, and adds the `"total"` key with the overall accuracy. |
