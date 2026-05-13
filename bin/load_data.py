import json
import numpy as np

def load_dataset(path):
    with open(path, "r") as f:
        data = json.load(f)
        f = 800 / (2 * np.tan(data["camera_angle_x"]/2))

        matrices = np.array([frame["transform_matrix"] for frame in data["frames"]])
        paths = np.array([frame["file_path"] for frame in data["frames"]])
        np.savez("./dataset_train.npz", f=f, matrices=matrices, paths=paths)

if __name__ == "__main__":
    load_dataset("Datasets/lego/transforms_test.json")
    data = np.load("dataset_train.npz", allow_pickle=True)
    f = data["f"]
    matrices = data["matrices"]
    paths = data["paths"]
    print(f)
        