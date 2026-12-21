import argparse
from pathlib import Path
from constants import CATEGORIES_PATH,RAW_DATA_PATH,PROCESSED_DATA_PATH
import categories.categories as c
import urllib.request, urllib.parse
import os
import json
import copy
import math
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
- max_rec: maximum output length

description:
using the original drawing, create an array where each item has the following values:
- word: the label of the record
- ratio: the percentage of completeness of the drawing
- drawing: the partial drawing, in the same format as the original dataset:
  a list of strokes, each stroke being [[x0, x1, ...], [y0, y1, ...]]
"""
def transform(raw_record,max_rec = math.inf):

    #max_rec = inf means no limit: a record is saved at every point
    add_to_ratio = 0 if math.isinf(max_rec) else 1/max_rec
    res = []
    
    total_pixel_count = 0
    #xs = stroke[0], ys = stroke[1]
    for xs, ys in raw_record["drawing"]:
        for i in range(len(xs) - 1):
            total_pixel_count += count_pixels(xs[i], ys[i], xs[i + 1], ys[i + 1])

    #draw contains all the points needed to recreate the image
    draw = []
    pixel_count = 0
    threshold = 0
    for xs, ys in raw_record["drawing"]:
        #same format as the original dataset: cur = [[x0, x1, ...], [y0, y1, ...]]
        cur = [[xs[0]], [ys[0]]]
        draw.append(cur)
        for i in range(1,len(xs)):
            cur[0].append(xs[i])
            cur[1].append(ys[i])
            pixel_count += count_pixels(xs[i-1], ys[i-1], xs[i], ys[i])
            ratio = pixel_count/total_pixel_count
            if(ratio == 1 or ratio >= threshold):
                res.append({
                    "key_id":raw_record["key_id"],
                    "word":raw_record["word"],
                    "completeness":ratio,
                    #"recognized":raw_record["recognized"],
                    "drawing":copy.deepcopy(draw),
                })
                #with no limit the threshold stays at 0 (adding 0 would loop forever)
                while(add_to_ratio > 0 and ratio>= threshold):
                    threshold+=add_to_ratio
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
returns the path of the saved file: out_dir/cleaned_<size>_<images_per_category>_<max_rec>.ndjson
"""
def full_process(size , images_per_category = math.inf, max_rec = math.inf, out_dir = PROCESSED_DATA_PATH):
    categories_path = CATEGORIES_PATH/(str(size)+".txt")

    if(not categories_path.exists()):
        raise FileNotFoundError(f"no categories file for size {size}: {categories_path}")
    categories = c.get_categories(categories_path)
    extract(categories)

    #NOTE: a file with the same parameters is overwritten
    file_name = f"cleaned_{size}_{format_param(images_per_category)}_{format_param(max_rec)}.ndjson"
    cur_out_file = os.path.join(out_dir, file_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(cur_out_file,"w"):
                pass
    for cat in categories:
    
        cur_in_file = os.path.join(RAW_DATA_PATH,f"{cat}.ndjson")
        counter = 0
    
        with open(cur_in_file,"r") as f:
            for line in f:
                raw_record = json.loads(line)
                processed_records = transform(raw_record,max_rec)
                load(processed_records,cur_out_file)
                counter+=1
                if counter>=images_per_category:
                    break
    return cur_out_file
"""
size is how many categories we want
image_per_category is how images from the original dataset we want for each category
max_rec is how many record we can generate from one image
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    #nargs="?" makes the positional arguments optional so the defaults are used
    #type=float so "inf" can be passed for no limit
    parser.add_argument("size",type=int,nargs="?",default=10)
    parser.add_argument("images_per_category",type=float,nargs="?",default=10)
    parser.add_argument("max_rec",type=float,nargs="?",default=10)
    args = parser.parse_args()
    size = args.size
    images_per_category = args.images_per_category
    max_rec = args.max_rec
    print(size)
    out_file = full_process(size,images_per_category,max_rec)
    print(f"done, saved to {out_file}")