import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# === Charge tes données ===
data = np.load("../Datasets/marshall/marshall_train_large_base.npz", allow_pickle=True)
poses = data["matrices"]           # (N, 4, 4)
focal = data["f"]
paths = data["paths"]
N = poses.shape[0]

print(f"{N} poses, focale = {focal}")
print(f"Première pose :\n{poses[0]}")

# === Stats utiles ===
positions = poses[:, :3, 3]
dists_origin = np.linalg.norm(positions, axis=1)
print(f"\nDistance caméra → origine : min={dists_origin.min():.3f}, max={dists_origin.max():.3f}")
print(f"Position moyenne : {positions.mean(axis=0)}")

# Estimation grossière de l'objet (au coin de la feuille, à ajuster)
obj_pos = np.array([0.10, 0.10, 0.0])

# === Plot ===
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

# Marqueurs scène
ax.scatter(0, 0, 0, c="orange", s=300, marker="*", label="origine (coin ArUco)")
ax.scatter(*obj_pos, c="red", s=150, marker="o", label="objet (estimé)")

L = 0.08  # longueur des axes caméra
for i, T in enumerate(poses):
    C = T[:3, 3]
    x_axis, y_axis, z_axis = T[:3, 0], T[:3, 1], T[:3, 2]

    ax.scatter(*C, c="k", s=40)
    ax.text(C[0], C[1], C[2], f"  {i}", fontsize=9)

    # Trièdre local de la caméra
    ax.quiver(*C, *x_axis, length=L, color="r", arrow_length_ratio=0.25)
    ax.quiver(*C, *y_axis, length=L, color="g", arrow_length_ratio=0.25)
    ax.quiver(*C, *z_axis, length=L, color="b", arrow_length_ratio=0.25)

    # Direction de regard : +Z si OpenCV, -Z si Blender
    end_opencv  = C + z_axis * 1.0
    end_blender = C - z_axis * 1.0
    ax.plot([C[0], end_opencv[0]],  [C[1], end_opencv[1]],  [C[2], end_opencv[2]],  "b--", alpha=0.4)
    ax.plot([C[0], end_blender[0]], [C[1], end_blender[1]], [C[2], end_blender[2]], "c:",  alpha=0.4)

ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
ax.set_title("Bleu pointillé = direction +Z (regard OpenCV)\nCyan pointillé = direction -Z (regard Blender/NeRF)")
ax.legend(loc="upper left")

# Cadrage équilibré
all_pts = np.vstack([positions, [[0, 0, 0]], [obj_pos]])
mid = all_pts.mean(axis=0)
span = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() * 0.7
ax.set_xlim(mid[0]-span, mid[0]+span)
ax.set_ylim(mid[1]-span, mid[1]+span)
ax.set_zlim(mid[2]-span, mid[2]+span)

plt.tight_layout()
plt.savefig("poses_check.png", dpi=120)
fig.write_html("poses_check.html", auto_open=False)
print("→ poses_check.html généré")