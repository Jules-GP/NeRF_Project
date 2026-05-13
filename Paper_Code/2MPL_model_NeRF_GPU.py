"""
NeRF — implémentation fidèle du papier avec hierarchical sampling.
"""
import os
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
L_XYZ   = 10
L_DIR   = 4
DIM_XYZ = 3 * 2 * L_XYZ
DIM_DIR = 3 * 2 * L_DIR


# ---------------------------------------------------------------------------
# POSITIONAL ENCODING
# ---------------------------------------------------------------------------
def positional_encoding(p, L):
    freqs = 2.0 ** torch.arange(L, dtype=p.dtype, device=p.device)
    x = p.unsqueeze(-1) * freqs * torch.pi
    return torch.cat([torch.sin(x).reshape(p.shape[0], -1),
                      torch.cos(x).reshape(p.shape[0], -1)], dim=-1)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
class NeRFMLP(nn.Module):
    def __init__(self, hidden=256, skip=4):
        super().__init__()
        self.skip = skip
        self.pts_linears = nn.ModuleList([nn.Linear(DIM_XYZ, hidden)])
        for i in range(1, 8):
            in_d = hidden + DIM_XYZ if i == skip else hidden
            self.pts_linears.append(nn.Linear(in_d, hidden))
        self.sigma_linear   = nn.Linear(hidden, 1)
        self.feature_linear = nn.Linear(hidden, hidden)
        self.rgb_linear     = nn.Linear(hidden + DIM_DIR, hidden // 2)
        self.output_linear  = nn.Linear(hidden // 2, 3)

    def forward(self, pts_enc, dirs_enc):
        x = pts_enc
        for i, layer in enumerate(self.pts_linears):
            if i == self.skip:
                x = torch.cat([x, pts_enc], dim=-1)
            x = F.relu(layer(x))
        sigma = F.softplus(self.sigma_linear(x).squeeze(-1))
        feat  = self.feature_linear(x)
        h     = F.relu(self.rgb_linear(torch.cat([feat, dirs_enc], dim=-1)))
        rgb   = torch.sigmoid(self.output_linear(h))
        return rgb, sigma


# ---------------------------------------------------------------------------
# RAYS
# ---------------------------------------------------------------------------
def get_rays(H, W, f, T, device):
    R = T[:3, :3]
    t = T[:3,  3]
    u = torch.arange(W, dtype=torch.float32, device=device)
    v = torch.arange(H, dtype=torch.float32, device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    cx, cy = W / 2.0, H / 2.0
    dirs_cam = torch.stack([
        (uu - cx) / f,
        -(vv - cy) / f,   # y négatif
        -torch.ones_like(uu)  # z négatif
    ], dim=-1).reshape(-1, 3)
    dirs_world = dirs_cam @ R
    dirs_world = dirs_world / dirs_world.norm(dim=-1, keepdim=True)
    origins    = t.expand(H * W, -1)
    return origins, dirs_world


# ---------------------------------------------------------------------------
# STRATIFIED SAMPLING (coarse)
# ---------------------------------------------------------------------------
def sample_stratified(origins, directions, t_near, t_far, N, device, perturb=True):
    B = origins.shape[0]
    t_vals = torch.linspace(0.0, 1.0, N, device=device)
    z      = t_near + t_vals * (t_far - t_near)             # (N,)
    z      = z.expand(B, -1)                                 # (B, N)

    if perturb:
        mids = 0.5 * (z[:, :-1] + z[:, 1:])
        upper = torch.cat([mids, z[:, -1:]], dim=-1)
        lower = torch.cat([z[:, :1], mids], dim=-1)
        z = lower + (upper - lower) * torch.rand_like(z)

    pts = origins[:, None, :] + z[:, :, None] * directions[:, None, :]
    return pts, z


# ---------------------------------------------------------------------------
# IMPORTANCE SAMPLING (fine) — sur les t_mid (intervalles entre coarse)
# ---------------------------------------------------------------------------
def sample_pdf(z_vals, weights, N_f, device, perturb=True):
    """
    z_vals  : (B, N_c)
    weights : (B, N_c)  — poids T*alpha du coarse
    Returns : (B, N_f) nouvelles valeurs de t
    """
    B, N_c = z_vals.shape

    # bins = points milieux entre les z coarse → (B, N_c-1)
    bins = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])

    # PDF sur N_c-2 intervalles intérieurs (on enlève premier et dernier poids)
    w = weights[:, 1:-1] + 1e-5                             # (B, N_c-2)
    pdf = w / w.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)  # (B, N_c-1)

    # tirage
    if perturb:
        u = torch.rand(B, N_f, device=device)
    else:
        u = torch.linspace(0., 1., N_f, device=device).expand(B, -1)
    u = u.contiguous()

    # inverse CDF
    inds  = torch.searchsorted(cdf.contiguous(), u, right=True)
    below = (inds - 1).clamp(min=0)
    above = inds.clamp(max=cdf.shape[-1] - 1)

    cdf_g_below = torch.gather(cdf,  1, below)
    cdf_g_above = torch.gather(cdf,  1, above)
    bins_below  = torch.gather(bins, 1, below.clamp(max=bins.shape[-1] - 1))
    bins_above  = torch.gather(bins, 1, above.clamp(max=bins.shape[-1] - 1))

    denom  = (cdf_g_above - cdf_g_below).clamp(min=1e-5)
    z_fine = bins_below + (u - cdf_g_below) / denom * (bins_above - bins_below)
    return z_fine


# ---------------------------------------------------------------------------
# VOLUME RENDERING
# ---------------------------------------------------------------------------
def render_rays(model, origins, directions, z_vals, white_bkgd=True):
    B, N = z_vals.shape
    pts = origins[:, None, :] + z_vals[:, :, None] * directions[:, None, :]

    pts_flat  = pts.reshape(-1, 3)
    dirs_flat = directions[:, None, :].expand(-1, N, -1).reshape(-1, 3)

    pts_enc  = positional_encoding(pts_flat,  L_XYZ)
    dirs_enc = positional_encoding(dirs_flat, L_DIR)

    rgb_flat, sigma_flat = model(pts_enc, dirs_enc)
    rgb   = rgb_flat.reshape(B, N, 3)
    sigma = sigma_flat.reshape(B, N)

    deltas = z_vals[:, 1:] - z_vals[:, :-1]
    deltas = torch.cat([deltas,
                        torch.full((B, 1), 1e10, device=z_vals.device)], dim=-1)

    alpha = 1.0 - torch.exp(-sigma * deltas)
    T_acc = torch.cumprod(
        torch.cat([torch.ones(B, 1, device=z_vals.device),
                   1.0 - alpha[:, :-1] + 1e-10], dim=-1), dim=-1)
    weights = T_acc * alpha
    rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)

    # fond blanc — comme white_bkgd=True dans le papier
    if white_bkgd:
        acc = weights.sum(dim=-1, keepdim=True)
        rgb_map = rgb_map + (1.0 - acc)

    return rgb_map, weights


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
def load_dataset(json_path, img_root, device):
    with open(json_path) as fp:
        data = json.load(fp)
    H, W, f_val = None, None, None
    imgs, mats = [], []
    for frame in data["frames"]:
        path = f"{img_root}/{frame['file_path']}.png"
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        if raw is None:
            continue
        raw = raw.astype(np.float32) / 255.0
        if H is None:
            H, W  = raw.shape[:2]
            f_val = W / (2.0 * np.tan(data["camera_angle_x"] / 2.0))
        if raw.shape[2] == 4:
            rgb_np   = raw[:, :, :3]
            alpha_np = raw[:, :, 3:4]
            img_np   = rgb_np * alpha_np + (1.0 - alpha_np)
        else:
            img_np = raw[:, :, :3]
        imgs.append(img_np)
        mats.append(np.array(frame["transform_matrix"], dtype=np.float32))
    images   = torch.tensor(np.stack(imgs), dtype=torch.float32, device=device)
    matrices = torch.tensor(np.stack(mats), dtype=torch.float32, device=device)
    print(f"Loaded {len(imgs)} images  {H}×{W}  f={f_val:.1f}")
    return images, matrices, float(f_val), H, W


# ---------------------------------------------------------------------------
# RENDER (full pipeline coarse + fine)
# ---------------------------------------------------------------------------
def render_full(coarse_mlp, fine_mlp, origins, directions,
                t_near, t_far, N_c, N_f, device, perturb=True):
    _, z_c = sample_stratified(origins, directions, t_near, t_far, N_c, device, perturb)
    rgb_c, weights_c = render_rays(coarse_mlp, origins, directions, z_c)

    z_f = sample_pdf(z_c, weights_c.detach(), N_f, device, perturb)
    z_combined, _ = torch.sort(torch.cat([z_c, z_f], dim=-1), dim=-1)
    rgb_f, _ = render_rays(fine_mlp, origins, directions, z_combined)

    return rgb_c, rgb_f, weights_c


# ---------------------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------------------
def train(json_path, img_root, run_name,
          n_iterations=300000, batch_size=1024,
          N_coarse=64, N_fine=128,
          t_near=2.0, t_far=6.0,
          render_every=10000, save_every=10000, lr=5e-4):

    os.makedirs(f"{run_name}/images", exist_ok=True)
    os.makedirs(f"{run_name}/models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    images, matrices, f, H, W = load_dataset(json_path, img_root, device)
    N_imgs = images.shape[0]

    coarse_mlp = NeRFMLP().to(device)
    fine_mlp   = NeRFMLP().to(device)

    # un seul optimizer comme dans le papier
    params = list(coarse_mlp.parameters()) + list(fine_mlp.parameters())
    opt    = torch.optim.Adam(params, lr=lr)

    decay = 0.1 ** (1.0 / n_iterations)
    sch   = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=decay)

    for i in range(n_iterations):
        coarse_mlp.train(); fine_mlp.train()

        idx = torch.randint(N_imgs, (1,)).item()
        img = images[idx]; T = matrices[idx]

        origins, directions = get_rays(H, W, f, T, device)
        perm = torch.randperm(H * W, device=device)[:batch_size]
        o_b, d_b = origins[perm], directions[perm]
        gt       = img.reshape(-1, 3)[perm]

        rgb_c, rgb_f, weights_c = render_full(
            coarse_mlp, fine_mlp, o_b, d_b,
            t_near, t_far, N_coarse, N_fine, device, perturb=True
        )

        loss_c = F.mse_loss(rgb_c, gt)
        loss_f = F.mse_loss(rgb_f, gt)
        loss   = loss_c + loss_f

        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()

        if i % 100 == 0:
            print(f"iter {i:7d}  loss_c {loss_c.item():.5f}  loss_f {loss_f.item():.5f}"
                  f"  lr {sch.get_last_lr()[0]:.2e}")
            print("weights_c max:", weights_c.max(dim=-1).values.mean().item())
            print("weights_c mean:", weights_c.mean().item())

        if i % render_every == 0 and i > 0:
            render_image(coarse_mlp, fine_mlp, matrices[0], f, H, W,
                         N_coarse, N_fine, t_near, t_far, 4096, device,
                         save_path=f"{run_name}/images/render_{i:07d}.png")

        if i % save_every == 0 and i > 0:
            torch.save(coarse_mlp.state_dict(), f"{run_name}/models/coarse_{i:07d}.pth")
            torch.save(fine_mlp.state_dict(),   f"{run_name}/models/fine_{i:07d}.pth")

    torch.save(coarse_mlp.state_dict(), f"{run_name}/models/coarse_final.pth")
    torch.save(fine_mlp.state_dict(),   f"{run_name}/models/fine_final.pth")
    return coarse_mlp, fine_mlp, device, f, matrices, H, W


# ---------------------------------------------------------------------------
# RENDER FULL IMAGE
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_image(coarse_mlp, fine_mlp, T, f, H, W,
                 N_c, N_f, t_near, t_far, chunk, device, save_path="render.png"):
    coarse_mlp.eval(); fine_mlp.eval()
    origins, directions = get_rays(H, W, f, T, device)
    all_C = []
    for start in range(0, H * W, chunk):
        o_b = origins[start:start + chunk]
        d_b = directions[start:start + chunk]
        rgb_c, rgb_f, weights_c = render_full(coarse_mlp, fine_mlp, o_b, d_b,
                               t_near, t_far, N_c, N_f, device, perturb=False)
        all_C.append(rgb_f)
    img = torch.cat(all_C).reshape(H, W, 3).clamp(0, 1).cpu().numpy()
    plt.imsave(save_path, img)
    print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    JSON_PATH = "Images/lego/transforms_train.json"
    IMG_ROOT  = "Images/lego"
    RUN_NAME  = "image_test_8"

    coarse_mlp, fine_mlp, device, f, matrices, H, W = train(
        json_path    = JSON_PATH,
        img_root     = IMG_ROOT,
        run_name     = RUN_NAME,
        n_iterations = 200000,
        batch_size   = 1024,
        N_coarse     = 64,
        N_fine       = 64,
        t_near       = 2.0,
        t_far        = 6.0,
        lr           = 5e-4
    )

    render_image(coarse_mlp, fine_mlp, matrices[0], f, H, W,
                 64, 128, 2.0, 6.0, 4096, device,
                 save_path=f"{RUN_NAME}/images/final.png")