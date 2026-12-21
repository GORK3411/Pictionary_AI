from constants import SEED,CATEGORIES_PATH
import random
import os
"""
num: how much categories needed.

create a list that contains "num" category.
if the list does not exist create a new one.
each category should be on a line.
"""
def get_categories(num : int):
    
    file_path = os.path.join(CATEGORIES_PATH,(str(num)+".txt"))

    if not os.path.exists(file_path):
        # find the file with 
        for i in range(num):
            must_path = os.path.join(CATEGORIES_PATH,(str(num - i)+".txt"))
            if os.path.exists(must_path):
                must_add = get_categories(num - i)
                all_categories = get_categories(345)
                create_categories(must_add,all_categories,num)
                break
        
    res = []
    with open(file_path) as f:
        for category in f:
            res.append(category.strip())
    return res


"""
save the list of categories in a file.
"""
def save_categories(categories):
    file_name = os.path.join(CATEGORIES_PATH,(str(len(categories))+".txt"))
    with open(file_name,"w") as f:
        for c in categories:
            f.write(c)
            f.write("\n")

"""
create a new list of categories.

inputs:
must_add: all the categories that needs to be included.
all: the list of all possible categories.
num : the size of the final list
"""
def create_categories(must_add,all,num):
    categories = list(must_add)
    set_res = set(categories)
    random.seed(SEED)
    while len(categories) < num:
        while True:
            cur = all[random.randint(0,len(all) - 1)]
            if(cur not in set_res):
                categories.append(cur)
                set_res.add(cur)
                break
    save_categories(categories)
