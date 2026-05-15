import numpy as np

data = np.load("../Datasets/marshall/marshall_train_large.npz")

print(data.files)

matrices = data["matrices"]
f = data["f"]
paths = data["paths"]

new_matrices = []
print(matrices)
# print(matrices[0])
# print(matrices[0])
R = matrices[0][:3, :3]
t = matrices[0][:3, 3]

print("matrice de rotation : " + str(R))
print("vecteur de translation : " + str(t))
for m in matrices:
    R = m[:3, :3]
    t = m[:3, 3]

    # nR = R.T
    # nt = -R@t
    # print(nR.shape)
    # print(nt.shape)
    flip_yz = np.diag([1, -1, -1, 1])
    T_blender = m @ flip_yz
    # T = np.vstack([
    #     np.hstack([nR, nt.reshape(3, 1)]),
    #     np.array([0, 0, 0, 1])
    # ])


    new_matrices.append(T_blender)

np.savez("../Datasets/marshall/marshall_train_large_modified2.npz", matrices=np.array(new_matrices), f=f, paths=paths)




