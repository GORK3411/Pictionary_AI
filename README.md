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

`experiment.py` trains and compares every model (the KNN baseline and the four CNNs) once per seed. It then reports the mean and standard deviation of their accuracy over the seeds.

### Usage

Run it from the project root, so that the relative paths in the config resolve:

```bash
python experiment.py configs/main_config.json
```

The script needs `train.pt`, `val.pt` and `test.pt` in the folder given by `split_directory`.

### Configuration

Each experiment is one JSON file in `configs/`. To run a new experiment, write a new JSON file; the code doesn't change.

```json
{
  "split_directory": "data\\split",
  "completeness": 0,
  "seeds": [31, 42, 53]
}
```

| Key               | Meaning                                                                         |
| ----------------- | ------------------------------------------------------------------------------- |
| `split_directory` | Folder holding `train.pt`, `val.pt` and `test.pt`                               |
| `completeness`    | Drawings below this completeness (0 to 1) are dropped; `0` keeps every drawing |
| `seeds`           | One full run (training and evaluation of every model) per seed                  |

### What it does

For each seed:

1. Sets the seed, builds the five models and trains them. The CNNs keep their best checkpoint by validation accuracy.
2. Scores every model on the test set, overall and by completion level (10%, 20%, …, 100%).
3. Saves the loss and accuracy curves of the CNNs.
4. Picks the CNN with the best validation accuracy and saves all its wrong predictions on the test set.

After the last seed, it computes the mean and standard deviation of each model's accuracy at each completion level over the seeds.

### Output

Every run writes to a new folder, `results/exp_<date>_<time>/`:

```
results/exp_2026-12-22_14-30-00/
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

In the score files, each row is a completion level and each column is a model. The last row, `total`, is the overall accuracy. In `<best model>_wrong_predictions.csv`, each row gives the index of the drawing in the test set, the true and predicted words, the model's confidence, the drawing's completeness and its top 3 guesses.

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
