# Source

https://github.com/googlecreativelab/quickdraw-dataset

# License

This data made available by Google, Inc. under the ([Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/)).

# Size

The full Quick Draw dataset has about 50 million drawings in 345 categories. This project uses the **simplified** version (strokes scaled to a 256×256 box and simplified), restricted to the 10 categories in `categories/10.txt`:

`The Eiffel Tower`, `apple`, `bicycle`, `car`, `cat`, `fish`, `house`, `star`, `sun`, `umbrella`

| Stage                                               | Size                                                       |
| --------------------------------------------------- | ---------------------------------------------------------- |
| Raw files (`data/raw/`, 10 categories)              | ~1.4 million drawings (123k to 183k per category), ~615 MB |
| Drawings used (`images_per_category = 1000`)        | 10,000 drawings (the first 1,000 of each category file)    |
| Partial drawings (`data/processed/cleaned_10_1000`) | 347,563 records (~35 per drawing on average), ~115 MB      |

The split is done by drawing (`key_id`), 80/10/10 within each category, so all the partial versions of one drawing end up in the same set:

| Set   | Drawings | Partial drawings (28×28 images) |
| ----- | -------- | ------------------------------- |
| train | 8,000    | 277,816                         |
| val   | 1,000    | 34,913                          |
| test  | 1,000    | 34,834                          |

Each image is a 28×28 `uint8` array of 0/1 pixels, with its class index and its completeness (0 to 1).

# How was it labeled

- **Class (the word)**: the drawings come from the online game _Quick, Draw!_. Each player was given a word and had 20 seconds to draw it, and the drawing is labelled with that word. So the label is the word the player was _asked_ to draw, not something a human annotator checked afterwards.
- **`recognized` flag**: the original data also says whether the game's own classifier recognized the drawing. This project does not use it: unrecognized drawings are kept.
- **Completeness**: added by this project in `etl.py`. Each drawing is replayed one segment at a time, and every intermediate version is saved. Its completeness is the number of pixels drawn so far divided by the total number of pixels of the full drawing (the line length is counted the same way the rasterizer draws it). The last version has completeness 1.0.

# Limitation

- **Geographic and cultural bias**: about 44% of the drawings used come from the US, followed by the UK, Canada and Germany. How people draw some objects (a house, a car) depends on where they live, so the model may work less well on drawings from other places.
- **Class imbalance in the partial drawings**: each class has the same number of drawings, but drawings with more points give more partial versions. In the training set, `cat` has 40,764 images and `The Eiffel Tower` only 18,457.
- **Correlated samples**: the partial versions of one drawing are very similar to each other, so the number of independent examples is really 10,000, not 347,563. The split by `key_id` prevents leaks between train, val and test.
- **Completeness is approximate**: it measures the share of pixels drawn, not the time spent or how recognizable the drawing is. The very early versions (a single line or dot) are often impossible to classify, even for a human.
- **Loss of information**: rasterizing to 28×28 loses fine details, the stroke order and the timing. The simplified data was also already smoothed by Google before this project.
