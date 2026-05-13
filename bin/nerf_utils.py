import numpy as np
import torch
import cv2
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt

class NeRF_v3(nn.Module):
    def __init__(self, L_xyz=10, L_dir=4, hidden=256, depth=8):
        super().__init__()

        self.L_xyz = L_xyz
        self.L_dir = L_dir

        self.dim_xyz = 3 + 3 * 2 * L_xyz
        self.dim_dir = 3 + 3 * 2 * L_dir
        

        self.pts_linears = nn.ModuleList(
            [nn.Linear(self.dim_xyz, hidden)] + [
                nn.Linear(hidden + self.dim_xyz, hidden) if i == 4 else nn.Linear(hidden, hidden)
                for i in range(1, depth)
            ]
        )

        self.sigma_linear = nn.Linear(hidden, 1)
        self.feature_linear = nn.Linear(hidden, hidden)
        self.views_linear = nn.Linear(hidden + self.dim_dir, hidden // 2)
        self.rgb_linear = nn.Linear(hidden // 2, 3)

    def forward(self, pts_enc, dirs):
        x = pts_enc
        for i, layer in enumerate(self.pts_linears):
            if i == 4:
                x = torch.cat([pts_enc, x], dim=-1)
            x = F.relu(layer(x))

        sigma_raw = self.sigma_linear(x).squeeze(-1)

        feat = self.feature_linear(x)         # (B*N, hidden)
        h    = torch.cat([feat, dirs], dim=-1)      # (B*N, hidden + )
        h    = F.relu(self.views_linear(h))     # (B*N, 128)
        rgb  = F.sigmoid(self.rgb_linear(h))    # (B*N, 3)

        return rgb, sigma_raw
    
def load_dataset(path, imgsPath, device):
    data = np.load(path)

    paths = data["paths"]
    matrices = data["matrices"]
    f = float(data["f"].item()) if hasattr(data["f"], 'item') else float(data["f"])
    images = []
    H, W = None, None
    for path in paths:
        raw  = cv2.imread(f"{imgsPath}/{path}.png", cv2.IMREAD_UNCHANGED)
        if raw is None : continue
        raw = raw.astype(np.float32) / 255.0

        if H is None or W is None:
            H, W = raw.shape[:2]

        if raw.shape[2] == 4: # SI RGBA
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        else: # SI RGB
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)


        if raw.shape[2] == 4:
            rgb_np   = raw[:, :, :3] # CANNAUX RGB
            alpha_np = raw[:, :, 3:4] # CANAL Alpha
            img_np   = rgb_np * alpha_np + (1.0 - alpha_np)
        else:
            img_np = raw[:, :, :3]

        images.append(img_np)

    images = torch.tensor(np.stack(images), dtype=torch.float32).to(device)
    matrices = torch.tensor(np.stack(matrices), dtype=torch.float32).to(device)

    return images, matrices, f, H, W

def load_models(ckpt_path, coarse_model, fine_model, L_xyz=10, L_dir=4, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    coarse_mlp = coarse_model(L_xyz, L_dir).to(device)
    fine_mlp   = fine_model(L_xyz, L_dir).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)

    if 'coarse_state_dict' in ckpt:
        coarse_mlp.load_state_dict(ckpt['coarse_state_dict'])
        fine_mlp.load_state_dict(ckpt['fine_state_dict'])
    else:
        # Vieux format coarse seul
        coarse_mlp.load_state_dict(ckpt)

    coarse_mlp.eval()
    fine_mlp.eval()
    return coarse_mlp, fine_mlp