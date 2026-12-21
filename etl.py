import argparse
from constants import CATEGORIES_PATH,RAW_DATA_PATH,PROCESSED_DATA_PATH,SPLIT_PATH
import category_util
import urllib.request, urllib.parse
import os
import json
import copy
import math
from split import split
from image_dataset_creator import create_dataset
"""
inputs:
- categories: list containing categories name

description:
download the simplified file for each category and save it in the data/raw directory
NOTE : need to add try catch in case the category doesn't exist
"""
def extract(categories : list[str]):
    base = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
    #out_dir = os.path.join("data","raw")
    out_dir = RAW_DATA_PATH
    os.makedirs(out_dir, exist_ok=True)
    for cat in categories:
        path = os.path.join(out_dir, f"{cat}.ndjson")
        if os.path.exists(path):                      # skip files already downloaded
            print(f"skip  {cat}")
            continue
        url = base + urllib.parse.quote(cat) + ".ndjson" # spaces → %20
        print(f"downloading {cat} ...")
        urllib.request.urlretrieve(url, path)

"""
inputs:
- raw_record: one record from the .ndjson files

description:
using the original drawing, create an array where each item has the following values:
- word: the label of the record
- ratio: the percentage of completeness of the drawing
- drawing: the partial drawing, in the same format as the original dataset:
  a list of strokes, each stroke being [[x0, x1, ...], [y0, y1, ...]]
"""
def transform(raw_record):

    res = []

    total_pixel_count = 0
    #xs = stroke[0], ys = stroke[1]
    for xs, ys in raw_record["drawing"]:
        for i in range(len(xs) - 1):
            total_pixel_count += count_pixels(xs[i], ys[i], xs[i + 1], ys[i + 1])

    #draw contains all the points needed to recreate the image
    draw = []
    pixel_count = 0
    for xs, ys in raw_record["drawing"]:
        #same format as the original dataset: cur = [[x0, x1, ...], [y0, y1, ...]]
        cur = [[xs[0]], [ys[0]]]
        draw.append(cur)
        for i in range(1,len(xs)):
            cur[0].append(xs[i])
            cur[1].append(ys[i])
            pixel_count += count_pixels(xs[i-1], ys[i-1], xs[i], ys[i])
            ratio = pixel_count/total_pixel_count
            res.append({
                    "key_id":raw_record["key_id"],
                    "word":raw_record["word"],
                    "completeness":ratio,
                    #"recognized":raw_record["recognized"],
                    "drawing":copy.deepcopy(draw),
                })
    return res

"""
inputs:
- draw: 2d array to edit
- x0: x of the first point
- y0: y of the first point
- x1: x of the second point
- y1: y of the second point

description:
return how many pixel will be added when drawing the stroke from the first point to the second point
"""
def count_pixels(x0, y0, x1, y1):
    """Set every pixel on the line from (x0, y0) to (x1, y1)."""
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    return steps + 1

"""
inputs:
- records: array of records to add
- file_path: the file to append

description:
append the file with the new records
"""

def load(records,file_path):
    json_records = []
    for rec in records:
        json_records.append(json.dumps(rec)+"\n")
    with open(file_path,"a") as f:
        f.writelines(json_records)
        

"""
format a number for the file name: 10.0 -> "10", inf -> "inf"
"""
def format_param(value):
    if math.isinf(value):
        return "inf"
    return str(int(value))

"""
size is how many categories we want
image_per_category is how images from the original dataset we want for each category
max_rec is how many record we can generate from one image
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    #nargs="?" makes the positional arguments optional so the defaults are used
    #type=float so "inf" can be passed for no limit
    parser.add_argument("categories_num",type=int,nargs="?",default=10)
    parser.add_argument("images_per_category",type=float,nargs="?",default=1000)
    args = parser.parse_args()
    categories_num = args.categories_num
    images_per_category = args.images_per_category

    categories = category_util.get_categories(categories_num)
    extract(categories)
    
    #NOTE: a file with the same parameters is overwritten
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
    cleaned_path = f"cleaned_{categories_num}_{format_param(images_per_category)}.ndjson"
    cleaned_path = os.path.join(PROCESSED_DATA_PATH, cleaned_path)
    with open(cleaned_path,"w"):
                pass
    
    for cat in categories:
        cur_in_file = os.path.join(RAW_DATA_PATH,f"{cat}.ndjson")
        counter = 0
        with open(cur_in_file,"r") as f:
            for line in f:
                raw_record = json.loads(line)
                processed_records = transform(raw_record)
                load(processed_records,cleaned_path)
                counter+=1
                if counter>=images_per_category:
                    break

    os.makedirs(SPLIT_PATH,exist_ok=True)
    split_file = split(cleaned_path,SPLIT_PATH)
    create_dataset(SPLIT_PATH,split_file,cleaned_path)