"""
NeRF — implémentation fidèle du papier (Mildenhall et al. 2020),
alignée sur le code officiel et yenchenlin/nerf-pytorch.

Cible : dataset Blender synthétique (ex. lego), fond blanc, near=2, far=6.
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
# +3 car on inclut l'input brut (include_input=True dans yenchenlin)
DIM_XYZ = 3 + 3 * 2 * L_XYZ      # = 63
DIM_DIR = 3 + 3 * 2 * L_DIR      # = 27


# ---------------------------------------------------------------------------
# POSITIONAL ENCODING
# Aligné yenchenlin :
#   - freq_bands = 2^k pour k in [0, L-1]
#   - PAS de pi
#   - include_input = True (on garde p brut en plus de sin/cos)
# ---------------------------------------------------------------------------
def positional_encoding(p, L):
    # p: (..., 3)
    freqs = 2.0 ** torch.arange(L, dtype=p.dtype, device=p.device)  # (L,)
    # (..., 3, L)
    x = p.unsqueeze(-1) * freqs
    # (..., 3*L)
    sin = torch.sin(x).reshape(*p.shape[:-1], -1)
    cos = torch.cos(x).reshape(*p.shape[:-1], -1)
    return torch.cat([p, sin, cos], dim=-1)


# ---------------------------------------------------------------------------
# MLP — 8 couches x 256, skip à la couche 4, branche view 1 couche x 128
# ---------------------------------------------------------------------------
class NeRFMLP(nn.Module):
    def __init__(self, hidden=256, skip=4):
        super().__init__()
        self.skip = skip
        self.pts_linears = nn.ModuleList([nn.Linear(DIM_XYZ, hidden)])
        for i in range(1, 8):
            in_d = hidden + DIM_XYZ if i == skip else hidden
            self.pts_linears.append(nn.Linear(in_d, hidden))

        # Branche densité + feature
        self.sigma_linear   = nn.Linear(hidden, 1)
        self.feature_linear = nn.Linear(hidden, hidden)

        # Branche view : une seule couche (code release officiel)
        self.views_linear = nn.Linear(hidden + DIM_DIR, hidden // 2)
        self.rgb_linear   = nn.Linear(hidden // 2, 3)

    def forward(self, pts_enc, dirs_enc):
        x = pts_enc
        for i, layer in enumerate(self.pts_linears):
            if i == self.skip:
                x = torch.cat([pts_enc, x], dim=-1)
            x = F.relu(layer(x))

        # Sigma : on renvoie le RAW (pas d'activation ici).
        # L'activation ReLU est appliquée DANS raw2outputs juste avant exp(),
        # comme dans yenchenlin (raw2alpha avec act_fn=F.relu).
        sigma_raw = self.sigma_linear(x).squeeze(-1)

        feat = self.feature_linear(x)
        h    = F.relu(self.views_linear(torch.cat([feat, dirs_enc], dim=-1)))
        rgb  = torch.sigmoid(self.rgb_linear(h))
        return rgb, sigma_raw


# ---------------------------------------------------------------------------
# RAYS
# IMPORTANT : on ne normalise PAS rays_d ici.
# Les viewdirs (normalisés) sont calculés séparément pour le MLP.
# ---------------------------------------------------------------------------
def get_rays(H, W, f, T, device):
    R = T[:3, :3]
    t = T[:3,  3]
    u = torch.arange(W, dtype=torch.float32, device=device)
    v = torch.arange(H, dtype=torch.float32, device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    cx, cy = W * 0.5, H * 0.5
    dirs_cam = torch.stack([
        (uu - cx) / f,
        -(vv - cy) / f,        # y inversé (convention OpenGL/Blender)
        -torch.ones_like(uu),  # z négatif (caméra regarde -z)
    ], dim=-1).reshape(-1, 3)
    # rotation cam -> monde
    rays_d = dirs_cam @ R.T   # équivalent à sum(dirs[..., None, :] * R, -1)
    rays_o = t.expand(H * W, -1)
    return rays_o, rays_d


# ---------------------------------------------------------------------------
# STRATIFIED SAMPLING (coarse)
# ---------------------------------------------------------------------------
def sample_stratified(origins, directions, t_near, t_far, N, device, perturb=True):
    B = origins.shape[0]
    t_vals = torch.linspace(0.0, 1.0, N, device=device)
    z = t_near + t_vals * (t_far - t_near)
    z = z.expand(B, -1).contiguous()

    if perturb:
        mids  = 0.5 * (z[:, :-1] + z[:, 1:])
        upper = torch.cat([mids, z[:, -1:]], dim=-1)
        lower = torch.cat([z[:, :1], mids], dim=-1)
        z = lower + (upper - lower) * torch.rand_like(z)

    return z


# ---------------------------------------------------------------------------
# IMPORTANCE SAMPLING (fine)
# ---------------------------------------------------------------------------
def sample_pdf(z_vals, weights, N_f, device, perturb=True):
    """
    z_vals  : (B, N_c)
    weights : (B, N_c) — poids T*alpha du coarse
    Returns : (B, N_f) nouveaux z
    """
    B, N_c = z_vals.shape
    bins = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])      # (B, N_c-1)

    w = weights[:, 1:-1] + 1e-5                        # (B, N_c-2)
    pdf = w / w.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)  # (B, N_c-1)

    if perturb:
        u = torch.rand(B, N_f, device=device)
    else:
        u = torch.linspace(0., 1., N_f, device=device).expand(B, -1).contiguous()
    u = u.contiguous()

    inds  = torch.searchsorted(cdf.contiguous(), u, right=True)
    below = (inds - 1).clamp(min=0)
    above = inds.clamp(max=cdf.shape[-1] - 1)

    cdf_below  = torch.gather(cdf,  1, below)
    cdf_above  = torch.gather(cdf,  1, above)
    bins_below = torch.gather(bins, 1, below.clamp(max=bins.shape[-1] - 1))
    bins_above = torch.gather(bins, 1, above.clamp(max=bins.shape[-1] - 1))

    denom  = (cdf_above - cdf_below).clamp(min=1e-5)
    z_fine = bins_below + (u - cdf_below) / denom * (bins_above - bins_below)
    return z_fine


# ---------------------------------------------------------------------------
# VOLUME RENDERING
# Aligné yenchenlin :
#   - dists multipliés par ||rays_d||
#   - bruit gaussien sur sigma_raw avant ReLU pendant le training (raw_noise_std)
#   - alpha = 1 - exp(-relu(sigma_raw + noise) * dists)
#   - fond blanc si white_bkgd
# ---------------------------------------------------------------------------
def render_rays(model, origins, directions, viewdirs, z_vals,
                white_bkgd=True, raw_noise_std=0.0):
    B, N = z_vals.shape
    pts = origins[:, None, :] + z_vals[:, :, None] * directions[:, None, :]

    pts_flat  = pts.reshape(-1, 3)
    dirs_flat = viewdirs[:, None, :].expand(-1, N, -1).reshape(-1, 3)

    pts_enc  = positional_encoding(pts_flat,  L_XYZ)
    dirs_enc = positional_encoding(dirs_flat, L_DIR)

    rgb_flat, sigma_raw_flat = model(pts_enc, dirs_enc)
    rgb       = rgb_flat.reshape(B, N, 3)
    sigma_raw = sigma_raw_flat.reshape(B, N)

    # deltas en distance euclidienne réelle le long du rayon
    deltas = z_vals[:, 1:] - z_vals[:, :-1]
    deltas = torch.cat(
        [deltas, torch.full((B, 1), 1e10, device=z_vals.device)], dim=-1
    )
    deltas = deltas * torch.norm(directions, dim=-1, keepdim=True)

    # bruit de régularisation sur sigma (uniquement à l'entraînement)
    if raw_noise_std > 0.0:
        noise = torch.randn_like(sigma_raw) * raw_noise_std
        sigma_raw = sigma_raw + noise

    sigma = F.relu(sigma_raw)
    alpha = 1.0 - torch.exp(-sigma * deltas)

    T_acc = torch.cumprod(
        torch.cat([torch.ones(B, 1, device=z_vals.device),
                   1.0 - alpha[:, :-1] + 1e-10], dim=-1), dim=-1)
    weights = T_acc * alpha
    rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)

    if white_bkgd:
        acc = weights.sum(dim=-1, keepdim=True)
        rgb_map = rgb_map + (1.0 - acc)

    return rgb_map, weights


# ---------------------------------------------------------------------------
# RENDER FULL (coarse + fine)
# ---------------------------------------------------------------------------
def render_full(coarse_mlp, fine_mlp, origins, directions, viewdirs,
                t_near, t_far, N_c, N_f, device,
                perturb=True, white_bkgd=True, raw_noise_std=0.0):

    z_c = sample_stratified(origins, directions, t_near, t_far, N_c, device, perturb)
    rgb_c, weights_c = render_rays(
        coarse_mlp, origins, directions, viewdirs, z_c,
        white_bkgd=white_bkgd, raw_noise_std=raw_noise_std,
    )

    z_f = sample_pdf(z_c, weights_c.detach(), N_f, device, perturb)
    z_combined, _ = torch.sort(torch.cat([z_c, z_f], dim=-1), dim=-1)
    rgb_f, weights_f = render_rays(
        fine_mlp, origins, directions, viewdirs, z_combined,
        white_bkgd=white_bkgd, raw_noise_std=raw_noise_std,
    )
    return rgb_c, rgb_f, weights_c


# ---------------------------------------------------------------------------
# DATASET (Blender synthétique)
# ---------------------------------------------------------------------------
def load_dataset(json_path, img_root, device, half_res=False):
    with open(json_path) as fp:
        data = json.load(fp)

    H, W, f_val = None, None, None
    imgs, mats = [], []
    for frame in data["frames"]:
        path = f"{img_root}/{frame['file_path']}.png"
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        # cv2 lit en BGRA, on passe en RGBA
        if raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        else:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        raw = raw.astype(np.float32) / 255.0

        if half_res:
            new_h, new_w = raw.shape[0] // 2, raw.shape[1] // 2
            raw = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if H is None:
            H, W  = raw.shape[:2]
            f_val = 0.5 * W / np.tan(0.5 * data["camera_angle_x"])

        if raw.shape[2] == 4:
            rgb_np   = raw[:, :, :3]
            alpha_np = raw[:, :, 3:4]
            img_np   = rgb_np * alpha_np + (1.0 - alpha_np)  # composite sur fond blanc
        else:
            img_np = raw[:, :, :3]

        imgs.append(img_np)
        mats.append(np.array(frame["transform_matrix"], dtype=np.float32))

    images   = torch.tensor(np.stack(imgs), dtype=torch.float32, device=device)
    matrices = torch.tensor(np.stack(mats), dtype=torch.float32, device=device)
    print(f"Loaded {len(imgs)} images  {H}x{W}  f={f_val:.2f}")
    return images, matrices, float(f_val), H, W


# ---------------------------------------------------------------------------
# UTILS
# ---------------------------------------------------------------------------
def mse2psnr(mse):
    return -10.0 * torch.log10(mse + 1e-10)


def update_lr(optimizer, step, lr_init, decay_steps=250_000, decay_rate=0.1):
    """Schedule exponentiel comme yenchenlin: lr_init -> lr_init*decay_rate sur decay_steps."""
    new_lr = lr_init * (decay_rate ** (step / decay_steps))
    for g in optimizer.param_groups:
        g["lr"] = new_lr
    return new_lr


# ---------------------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------------------
def train(json_path, img_root, run_name,
          n_iterations=200_000, batch_size=1024,
          N_coarse=64, N_fine=128,
          t_near=2.0, t_far=6.0,
          lr=5e-4, lr_decay_steps=250_000,
          precrop_iters=500, precrop_frac=0.5,
          raw_noise_std=1.0, white_bkgd=True,
          half_res=True,
          render_every=10_000, save_every=10_000):

    os.makedirs(f"{run_name}/images", exist_ok=True)
    os.makedirs(f"{run_name}/models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    images, matrices, f, H, W = load_dataset(json_path, img_root, device, half_res=half_res)
    N_imgs = images.shape[0]

    coarse_mlp = NeRFMLP().to(device)
    fine_mlp   = NeRFMLP().to(device)

    params = list(coarse_mlp.parameters()) + list(fine_mlp.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))

    # grilles de coordonnées pré-calculées (pour le tirage des pixels)
    coords_full = torch.stack(
        torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij",
        ), dim=-1,
    ).reshape(-1, 2)  # (H*W, 2)

    dH = int(H // 2 * precrop_frac)
    dW = int(W // 2 * precrop_frac)
    coords_crop = torch.stack(
        torch.meshgrid(
            torch.arange(H // 2 - dH, H // 2 + dH, device=device),
            torch.arange(W // 2 - dW, W // 2 + dW, device=device),
            indexing="ij",
        ), dim=-1,
    ).reshape(-1, 2)

    for i in range(n_iterations):
        coarse_mlp.train(); fine_mlp.train()

        idx = np.random.randint(N_imgs)
        img = images[idx]
        T   = matrices[idx]

        rays_o, rays_d = get_rays(H, W, f, T, device)
        rays_o = rays_o.reshape(-1, 3)
        rays_d = rays_d.reshape(-1, 3)
        target = img.reshape(-1, 3)

        # tirage des pixels (precrop sur les premières iters)
        coords = coords_crop if i < precrop_iters else coords_full
        sel = torch.randint(coords.shape[0], (batch_size,), device=device)
        pix = coords[sel]
        flat_idx = pix[:, 0] * W + pix[:, 1]

        o_b = rays_o[flat_idx]
        d_b = rays_d[flat_idx]
        gt  = target[flat_idx]

        # viewdirs : direction normalisée pour le MLP
        viewdirs = d_b / d_b.norm(dim=-1, keepdim=True)

        rgb_c, rgb_f, _ = render_full(
            coarse_mlp, fine_mlp, o_b, d_b, viewdirs,
            t_near, t_far, N_coarse, N_fine, device,
            perturb=True, white_bkgd=white_bkgd, raw_noise_std=raw_noise_std,
        )

        loss_c = F.mse_loss(rgb_c, gt)
        loss_f = F.mse_loss(rgb_f, gt)
        loss   = loss_c + loss_f

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        new_lr = update_lr(optimizer, i, lr, decay_steps=lr_decay_steps)

        if i % 100 == 0:
            psnr_f = mse2psnr(loss_f).item()
            print(f"iter {i:7d}  loss_c {loss_c.item():.5f}  loss_f {loss_f.item():.5f}"
                  f"  PSNR_f {psnr_f:.2f}  lr {new_lr:.2e}")

        if render_every > 0 and i % render_every == 0 and i > 0:
            render_image(
                coarse_mlp, fine_mlp, matrices[0], f, H, W,
                N_coarse, N_fine, t_near, t_far, 4096, device,
                save_path=f"{run_name}/images/render_{i:07d}.png",
                white_bkgd=white_bkgd,
            )

        if save_every > 0 and i % save_every == 0 and i > 0:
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
                 N_c, N_f, t_near, t_far, chunk, device,
                 save_path="render.png", white_bkgd=True):
    coarse_mlp.eval(); fine_mlp.eval()
    rays_o, rays_d = get_rays(H, W, f, T, device)
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    viewdirs = rays_d / rays_d.norm(dim=-1, keepdim=True)

    out = []
    for s in range(0, H * W, chunk):
        e = s + chunk
        _, rgb_f, _ = render_full(
            coarse_mlp, fine_mlp,
            rays_o[s:e], rays_d[s:e], viewdirs[s:e],
            t_near, t_far, N_c, N_f, device,
            perturb=False, white_bkgd=white_bkgd, raw_noise_std=0.0,
        )
        out.append(rgb_f)

    img = torch.cat(out).reshape(H, W, 3).clamp(0, 1).cpu().numpy()
    plt.imsave(save_path, img)
    print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    JSON_PATH = "Images/lego/transforms_train.json"
    IMG_ROOT  = "Images/lego"
    RUN_NAME  = "image_test_9"

    coarse_mlp, fine_mlp, device, f, matrices, H, W = train(
        json_path      = JSON_PATH,
        img_root       = IMG_ROOT,
        run_name       = RUN_NAME,
        n_iterations   = 200_000,
        batch_size     = 1024,
        N_coarse       = 64,
        N_fine         = 128,
        t_near         = 2.0,
        t_far          = 6.0,
        lr             = 5e-4,
        lr_decay_steps = 250_000,
        precrop_iters  = 500,
        precrop_frac   = 0.5,
        raw_noise_std  = 1.0,
        white_bkgd     = True,
        half_res       = True,    # 400x400 au lieu de 800x800 -> beaucoup plus rapide
        render_every   = 10_000,
        save_every     = 10_000,
    )

    render_image(
        coarse_mlp, fine_mlp, matrices[0], f, H, W,
        64, 128, 2.0, 6.0, 4096, device,
        save_path=f"{RUN_NAME}/images/final.png",
        white_bkgd=True,
    )