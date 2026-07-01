import json
import os
from collections import defaultdict
from pprint import pprint

'''
this script can be used to count in how many files the different classes of 
the dataset appear to manually check for potential imbalances
'''


classes = defaultdict(int)

p = "data/custom/masks/"
for label_file in os.listdir(p):
    if label_file.endswith("json"):
        # print(p + label_file)
        file = open(p + label_file, '+r').read()
        content = json.loads(file)
        
        classes_in_image = set()
        for shape in content["shapes"]:
            classes_in_image.add(shape["label"])
        
        for cls in classes_in_image:
            classes[cls] += 1

pprint(dict(classes))


