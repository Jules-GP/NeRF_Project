import numpy as np


data = np.load("../Datasets/marshall/marshall_test_large_modified.npz")
matrices = data["matrices"]
f = data["f"]

print(matrices)