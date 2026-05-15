import numpy as np
import cv2
import torch
import torch.nn.functional as F

def load_dataset(path, imgsPath, device, downscale=1):
    """
    Method to load the dataset for NeRF training.
    Args:
        path (str): Path to the .npz file containing the dataset information.
        imgsPath (str): Path to the directory containing the images.
        device (torch.device): The device to load the data onto (e.g., 'cuda' or 'cpu').
        downscale (int): Downsampling factor for images (1 = full, 2 = half, 4 = quarter, ...).

    Returns:
        images (torch.Tensor): A tensor containing the loaded images.
        matrices (torch.Tensor): A tensor containing the camera matrices.
        f (float): The focal length of the camera (scaled).
        H (int): The height of the images (scaled).
        W (int): The width of the images (scaled).
    """
    data = np.load(path)

    paths = data["paths"]
    matrices = data["matrices"]
    f = float(data["f"].item()) if hasattr(data["f"], 'item') else float(data["f"])
    images = []
    H, W = None, None
    for p in paths:
        raw = cv2.imread(f"{imgsPath}/{p}", cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        raw = raw.astype(np.float32) / 255.0

        # Downscale AVANT toute autre opération pour économiser de la mémoire
        if downscale > 1:
            new_h = raw.shape[0] // downscale
            new_w = raw.shape[1] // downscale
            raw = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if H is None or W is None:
            H, W = raw.shape[:2]

        if raw.shape[2] == 4:  # RGBA
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        else:  # RGB
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        if raw.shape[2] == 4:
            rgb_np   = raw[:, :, :3]
            alpha_np = raw[:, :, 3:4]
            img_np   = rgb_np * alpha_np + (1.0 - alpha_np)
        else:
            img_np = raw[:, :, :3]

        images.append(img_np)

    images = torch.tensor(np.stack(images), dtype=torch.float32).to(device)
    matrices = torch.tensor(np.stack(matrices), dtype=torch.float32).to(device)

    # IMPORTANT : adapter la focale au downscale
    f = f / downscale

    return images, matrices, f, H, W

def get_rays(H, W, f, T, device):
    """
    Compute ray origins and directions for all pixels in the image
    """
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