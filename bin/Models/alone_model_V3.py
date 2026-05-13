import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt

L_XYZ   = 10
L_DIR   = 4
DIM_XYZ = 3 + 3 * 2 * L_XYZ
DIM_DIR = 3 + 3 * 2 * L_DIR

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

def get_rays(H, W, f, T, device):

    R = T[:3, :3]   # (3,3)
    t = T[:3,  3]   # (3,)

    cx, cy = W / 2.0, H / 2.0
    u = torch.arange(W, dtype=torch.float32, device=device)
    v = torch.arange(H, dtype=torch.float32, device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij") # GRILLE DE COORDONNEES u, v

    x_cam = (uu - cx) / f
    y_cam = -(vv - cy) / f
    z_cam = -torch.ones_like(x_cam)

    d_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1).reshape(-1, 3)
    rays_d = d_cam @ R.T    # (H*W, 3)
    rays_o = t.expand(H*W, -1)   # (H*W, 3)

    return rays_o, rays_d


def sample_stratified(rays_o, rays_d, t_near, t_far, N, device, perturb = False):

    B = rays_o.shape[0]

    t_vals = torch.linspace(0.0, 1.0, N, device=device)
    z = t_near + t_vals * (t_far - t_near)   # (N,)
    z = z.expand(B, -1).contiguous() # (B, N)

    if perturb: # On evite que le model retienne les positions exactes
        mids  = 0.5 * (z[:, :-1] + z[:, 1:])        # (B, N-1)
        lower = torch.cat([z[:, :1],  mids], dim=-1)  # (B, N)
        upper = torch.cat([mids, z[:, -1:]], dim=-1)  # (B, N)
        z = lower + (upper - lower) * torch.rand_like(z)  # (B, N)

    points_3D = rays_o[:, None, :] + z[:,:,None] * rays_d[:,None,:]

    return z, points_3D

def volume_render(rgb, sigma_raw, z_vals, rays_d, white_bkgd = True, raw_noise_std = 0):

    B = rgb.shape[0]

    deltas = z_vals[:, 1:] - z_vals[:, :-1]          # (B, N-1)
    deltas = torch.cat([deltas, 1e10 * torch.ones(B, 1, device=z_vals.device)], dim=-1)
    deltas = deltas * torch.norm(rays_d, dim=-1, keepdim=True)


    if raw_noise_std > 0:
        sigma_raw = sigma_raw + torch.randn_like(sigma_raw) * raw_noise_std 
    
    sigma = F.relu(sigma_raw)

    alpha = 1.0 - torch.exp(-sigma * deltas)

    T = torch.cumprod(
        torch.cat([torch.ones(B, 1, device=z_vals.device), 1 - alpha[:, :-1] + 1e-10], dim=-1),
        dim=-1
    ) # (B, N)

    weights = T * alpha
    rgb_map = torch.sum(weights[:, :, None] * rgb, dim=1)

    if white_bkgd:
        acc = weights.sum(dim=-1, keepdim=True)
        rgb_map = rgb_map + (1.0 - acc)

    return rgb_map, weights

def positional_encoding(p, L):
    freqs = 2 ** torch.arange(L, dtype=p.dtype, device=p.device)
    x = p.unsqueeze(-1) * freqs
    sin = torch.sin(x).reshape(*p.shape[:-1], -1) # (N, 3*L)
    cos = torch.cos(x).reshape(*p.shape[:-1], -1) # (N, 3*L)

    return torch.cat([p, sin, cos], dim=-1)

def sample_pdf(z_vals, weights, N_f, device, perturb = False):

    B = z_vals.shape[0]

    if perturb:
        u = torch.rand(B, N_f, device=device)
    else:
        u = torch.linspace(0., 1., N_f, device=device).expand(B, -1).contiguous()
    u = u.contiguous()
    
    bins = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
    w = weights[:, 1:-1] + 1e-5
    pdf = w / w.sum(dim=-1, keepdim=True)

    cdf = torch.cumsum(pdf, dim=-1)   # (B, N_c-2)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1) # (B, N_c-1)

    inds = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True)

    below = (inds - 1).clamp(min=0)
    above = inds.clamp(max=cdf.shape[-1] - 1)

    cdf_below  = torch.gather(cdf,  1, below)
    cdf_above  = torch.gather(cdf,  1, above)
    bins_below = torch.gather(bins, 1, below.clamp(max=bins.shape[-1]-1))
    bins_above = torch.gather(bins, 1, above.clamp(max=bins.shape[-1]-1))

    denom  = (cdf_above - cdf_below).clamp(min=1e-5)
    z_fine = bins_below + (u - cdf_below) / denom * (bins_above - bins_below)

    return z_fine


def render_full(coarse_mlp, fine_mlp, origins, directions, viewdirs,
            t_near, t_far, N_c, N_f, device,
            perturb=True, white_bkgd=True, raw_noise_std=0.0):
    
    B = origins.shape[0]
    z_c, pts = sample_stratified(origins, directions, t_near, t_far, N_c, device, perturb=perturb)
    
    # aplatir pour le MLP : (B*N, 3)
    pts_flat  = pts.reshape(-1, 3)
    dirs_flat = viewdirs[:, None, :].expand(-1, N_c, -1).reshape(-1, 3)

    ## AJOUT DE L'ENCODAGE
    pts_enc = positional_encoding(pts_flat,  coarse_mlp.L_xyz)
    dirs_enc = positional_encoding(dirs_flat, coarse_mlp.L_dir)

    # BLOC F — forward MLP
    rgb_flat, sigma_raw_flat = coarse_mlp(pts_enc, dirs_enc)

    # reshape pour volume_render : (B, N, 3) et (B, N)
    rgb = rgb_flat.reshape(B, N_c, 3)
    sigma_raw = sigma_raw_flat.reshape(B, N_c)

    rgb_c, weights_c = volume_render(rgb, sigma_raw, z_c, directions, white_bkgd=white_bkgd, raw_noise_std=raw_noise_std)
    
    z_fine = sample_pdf(z_c, weights_c.detach(), N_f, device, perturb)

    z_combined, _ = torch.sort(torch.cat([z_c, z_fine], dim=-1), dim=-1)

    pts_fine      = origins[:, None, :] + z_combined[:, :, None] * directions[:, None, :]

    # aplatir
    pts_flat_f    = pts_fine.reshape(-1, 3)
    dirs_flat_f   = viewdirs[:, None, :].expand(-1, N_c + N_f, -1).reshape(-1, 3)

    # PE
    pts_enc_f     = positional_encoding(pts_flat_f,  coarse_mlp.L_xyz)
    dirs_enc_f    = positional_encoding(dirs_flat_f, coarse_mlp.L_dir)

    # fine MLP
    rgb_flat_f, sigma_raw_flat_f = fine_mlp(pts_enc_f, dirs_enc_f)

    # reshape
    rgb_f_vol     = rgb_flat_f.reshape(B, N_c + N_f, 3)
    sigma_raw_f   = sigma_raw_flat_f.reshape(B, N_c + N_f)

    # volume render
    rgb_f, _      = volume_render(rgb_f_vol, sigma_raw_f, z_combined, directions,
                                white_bkgd=white_bkgd, raw_noise_std=raw_noise_std)
    
    return rgb_c, rgb_f


def load_models(ckpt_path, L_xyz=10, L_dir=4, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    coarse_mlp = NeRF_v2(L_xyz, L_dir).to(device)
    fine_mlp   = NeRF_v2(L_xyz, L_dir).to(device)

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


class NeRF_v2(nn.Module):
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
    
@torch.no_grad()
def render_image(coarse_mlp, fine_mlp, rays_o, rays_d, t_near, t_far,
                 N_c, N_f, H, W, device, chunk=4096, save_path="render.png",
                 white_bkgd=True):
    coarse_mlp.eval()
    fine_mlp.eval()
    out = []
    for s in range(0, H * W, chunk):
        e    = s + chunk
        o_b  = rays_o[s:e]
        d_b  = rays_d[s:e]
        vd_b = d_b / d_b.norm(dim=-1, keepdim=True)

        _, rgb_f = render_full(coarse_mlp, fine_mlp, o_b, d_b, vd_b,
                               t_near, t_far, N_c, N_f, device,
                               perturb=False, white_bkgd=white_bkgd, raw_noise_std=0.0)
        out.append(rgb_f)

    img = torch.cat(out).reshape(H, W, 3).clamp(0, 1).cpu().numpy()
    plt.imsave(save_path, img)
    print(f"[render] saved → {save_path}")
 
 
def train(train_path, imgs_train_Path, test_path, imgs_test_Path, run_name,
          n_iters, batch_size, t_near, t_far, lr, device,
          N_c=64, N_f=128, L_xyz=10, L_dir=4, precrop_iters=500, precrop_frac=0.5,
          resume_from=None):

    os.makedirs(f"{run_name}/renders", exist_ok=True)
    os.makedirs(f"{run_name}/ckpts",   exist_ok=True)

    # ------------------------------------------------------------------ #
    # BLOC A — Chargement dataset
    # ------------------------------------------------------------------ #
    images_tr, matrices_tr, f, H, W = load_dataset(train_path, imgs_train_Path, device)
    images_te, matrices_te, _, _, _ = load_dataset(test_path, imgs_test_Path, device)
    N_train = images_tr.shape[0]

    # ------------------------------------------------------------------ #
    # Précalcul de TOUS les rayons train sur GPU (1 seule fois)
    # ------------------------------------------------------------------ #
    print("Précalcul des rayons...")
    all_rays_o = []
    all_rays_d = []
    for i in range(N_train):
        ro, rd = get_rays(H, W, f, matrices_tr[i], device)
        all_rays_o.append(ro)
        all_rays_d.append(rd)

    all_rays_o = torch.stack(all_rays_o)            # (N_train, H*W, 3)
    all_rays_d = torch.stack(all_rays_d)            # (N_train, H*W, 3)
    all_target = images_tr.reshape(N_train, H*W, 3) # (N_train, H*W, 3)
    print("Rayons précalculés.")

    print("rays_o sample:", all_rays_o[0][H*W//2])
    print("rays_d sample:", all_rays_d[0][H*W//2])
    print("matrices_tr[0]:", matrices_tr[0])

    # grille complète
    coords_full = torch.stack(
        torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij"
        ), dim=-1
    ).reshape(-1, 2)   # (H*W, 2)

    # grille centrale (precrop)
    dH = int(H // 2 * precrop_frac)
    dW = int(W // 2 * precrop_frac)
    coords_crop = torch.stack(
        torch.meshgrid(
            torch.arange(H//2 - dH, H//2 + dH, device=device),
            torch.arange(W//2 - dW, W//2 + dW, device=device),
            indexing="ij"
        ), dim=-1
    ).reshape(-1, 2)   # (dH*dW*4, 2)

    # ------------------------------------------------------------------ #
    # Modèles + optimizer
    # ------------------------------------------------------------------ #
    coarse_mlp = NeRF_v2(L_xyz, L_dir).to(device)
    fine_mlp   = NeRF_v2(L_xyz, L_dir).to(device)
    params     = list(coarse_mlp.parameters()) + list(fine_mlp.parameters())
    optimizer  = torch.optim.Adam(params, lr=lr)

    # ------------------------------------------------------------------ #
    # Chargement checkpoint (resume)
    # ------------------------------------------------------------------ #
    start_iter = 0
    if resume_from is not None:
        print(f"Reprise depuis {resume_from}")
        ckpt = torch.load(resume_from, map_location=device)

        if 'coarse_state_dict' in ckpt:
            coarse_mlp.load_state_dict(ckpt['coarse_state_dict'])
            fine_mlp.load_state_dict(ckpt['fine_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_iter = ckpt['iter'] + 1
            print(f"  Reprise à l'itération {start_iter}")
        else:
            fine_path = resume_from.replace("model_coarse_", "coarse_fine_")
            coarse_mlp.load_state_dict(ckpt)
            fine_mlp.load_state_dict(torch.load(fine_path, map_location=device))
            try:
                start_iter = int(resume_from.split("_")[-1].replace(".pth", "")) + 1
            except:
                start_iter = 0
            print(f"  Anciens poids chargés (optimizer réinitialisé), reprise à {start_iter}")

    # ------------------------------------------------------------------ #
    # Boucle d'entraînement
    # ------------------------------------------------------------------ #
    for i in range(start_iter, n_iters):
        coarse_mlp.train()
        fine_mlp.train()

        # BLOC B — tirage image + pixels aléatoires
        idx  = torch.randint(N_train, (1,)).item()

        coords = coords_crop if i < precrop_iters else coords_full
        sel = torch.randint(coords.shape[0], (batch_size,), device=device)
        pix = coords[sel]
        flat_idx = pix[:, 0] * W + pix[:, 1]

        o_b = all_rays_o[idx][flat_idx]
        d_b = all_rays_d[idx][flat_idx]
        gt  = all_target[idx][flat_idx]

        # viewdirs normalisés pour le MLP
        viewdirs = d_b / d_b.norm(dim=-1, keepdim=True)   # (B, 3)

        # BLOC D — rendering complet coarse + fine
        rgb_c, rgb_f = render_full(coarse_mlp, fine_mlp, o_b, d_b, viewdirs,
                                   t_near, t_far, N_c, N_f, device,
                                   perturb=True, white_bkgd=True, raw_noise_std=1.0)

        # BLOC H — loss MSE
        loss = F.mse_loss(rgb_c, gt) + F.mse_loss(rgb_f, gt)

        # BLOC I — backward + step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # logs
        if i % 100 == 0:
            psnr_f = -10.0 * torch.log10(F.mse_loss(rgb_f, gt).detach() + 1e-10)
            print(f"iter {i:6d}  loss {loss.item():.5f}  PSNR_f {psnr_f.item():.2f} dB")

        # render de validation sur une vue test
        if i % 100 == 0 and i > 0:
            torch.cuda.empty_cache()
            ro_te, rd_te = get_rays(H, W, f, matrices_te[0], device)
            render_image(coarse_mlp, fine_mlp, ro_te, rd_te, t_near, t_far, N_c, N_f,
                         H, W, device,
                         save_path=f"{run_name}/renders/iter_{i:06d}.png")
            torch.cuda.empty_cache()

        # checkpoint
        if i % 100 == 0 and i > 0:
            torch.save({
                'iter': i,
                'coarse_state_dict':    coarse_mlp.state_dict(),
                'fine_state_dict':      fine_mlp.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, f"{run_name}/ckpts/checkpoint_{i:06d}.pth")
            print(f"  Checkpoint sauvegardé à l'itération {i}")

    # ------------------------------------------------------------------ #
    # Fin — checkpoint final + render final
    # ------------------------------------------------------------------ #
    torch.save({
        'iter': n_iters - 1,
        'coarse_state_dict':    coarse_mlp.state_dict(),
        'fine_state_dict':      fine_mlp.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, f"{run_name}/ckpts/checkpoint_final.pth")
    print("Checkpoint final sauvegardé.")

    ro_te, rd_te = get_rays(H, W, f, matrices_te[0], device)
    render_image(coarse_mlp, fine_mlp, ro_te, rd_te, t_near, t_far, N_c, N_f,
                 H, W, device,
                 save_path=f"{run_name}/renders/final.png")

    print("Entraînement terminé.")
    return coarse_mlp, fine_mlp

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train(
        train_path  = "Datasets/lego/dataset_train.npz",
        imgs_train_Path = "Datasets/lego/",
        # test_path   = "Datasets/lego/dataset_test.npz",
        # imgs_test_Path = "Datasets/lego/dataset_test",

        test_path   = "Datasets/lego/dataset_test.npz",
        imgs_test_Path = "Datasets/lego/",

        run_name    = "run_v4_3",
        n_iters     = 500_000,
        batch_size  = 1024,
        t_near      = 2.0,
        t_far       = 6.0,
        lr          = 5e-4,
        device      = device,
        L_xyz = 10,
        L_dir = 4,
        precrop_iters=500, 
        precrop_frac=0.5
    )