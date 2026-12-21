import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42
CATEGORIES_PATH = os.path.join(ROOT, "categories")
DATA_PATH = os.path.join(ROOT, "data")
PROCESSED_DATA_PATH = os.path.join(DATA_PATH, "processed")
RAW_DATA_PATH = os.path.join(DATA_PATH, "raw")
CLEANED_PATH = os.path.join(PROCESSED_DATA_PATH, "cleaned.ndjson")
EXPERIMENTS_PATH = os.path.join(ROOT, "experiments")
SPLIT_PATH = os.path.join(DATA_PATH,"split")
