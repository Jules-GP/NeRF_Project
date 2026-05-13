import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import json
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
L = 10  # positional encoding levels
INPUT_DIM = 5 * L * 2  # 100

# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, 4)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        rgb   = torch.sigmoid(x[:, :3])
        sigma = F.softplus(x[:, 3])
        return rgb, sigma


# ---------------------------------------------------------------------------
# POSITIONAL ENCODING (full GPU)
# ---------------------------------------------------------------------------
def positional_encoding(p, L):
    """p : (N, D) tensor on device → (N, D*L*2) tensor"""
    freqs = 2.0 ** torch.arange(L, dtype=p.dtype, device=p.device)  # (L,)
    x = p.unsqueeze(-1) * freqs * torch.pi   # (N, D, L)
    sins = torch.sin(x).reshape(p.shape[0], -1)  # (N, D*L)
    coss = torch.cos(x).reshape(p.shape[0], -1)  # (N, D*L)
    return torch.cat([sins, coss], dim=-1)        # (N, D*L*2)


# ---------------------------------------------------------------------------
# RAYS  (full GPU)
# ---------------------------------------------------------------------------
def get_rays(H, W, f, T, device):
    """
    T  : (4,4) tensor, caméra → monde (convention Blender)
    Returns:
        Dw : (H*W, 3)  directions normalisées dans le repère monde
        ow : (3,)      origine (position caméra dans le monde)
    """
    R = T[:3, :3]
    t = T[:3,  3]

    cx, cy = W / 2.0, H / 2.0
    u = torch.arange(W, dtype=torch.float32, device=device)
    v = torch.arange(H, dtype=torch.float32, device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij")          # (H, W) each

    x_cam = (uu - cx) / f
    y_cam = (vv - cy) / f
    z_cam = torch.ones_like(x_cam)

    Dcam = torch.stack([x_cam, y_cam, z_cam], dim=-1).reshape(-1, 3)  # (H*W, 3)

    Dw = Dcam @ R                                          # (H*W, 3)
    Dw = Dw / Dw.norm(dim=-1, keepdim=True)               # normalise
    ow = t                                                 # (3,)
    return Dw, ow


# ---------------------------------------------------------------------------
# SAMPLE POINTS  (full GPU)
# ---------------------------------------------------------------------------
def sample_points(Dw, ow, t_near, t_far, N, device):
    """
    Dw  : (B, 3)
    ow  : (3,)
    Returns:
        P     : (B, N, 3)
        delta : (N,)
    """
    t = torch.linspace(t_near, t_far, N, device=device)          # (N,)
    delta = torch.cat([t[1:] - t[:-1], torch.tensor([1e10], device=device)])  # (N,)

    P = ow[None, None, :] + t[None, :, None] * Dw[:, None, :]    # (B, N, 3)
    return P, delta


# ---------------------------------------------------------------------------
# VOLUME RENDERING  (full GPU)
# ---------------------------------------------------------------------------
def volume_rendering(c, sigma, delta):
    """
    c     : (B, N, 3)
    sigma : (B, N)
    delta : (N,)
    Returns C : (B, 3)
    """
    A = 1.0 - torch.exp(-sigma * delta[None, :])                  # (B, N)
    T = torch.cumprod(1.0 - A, dim=-1)
    T = torch.cat([torch.ones(T.shape[0], 1, device=T.device), T[:, :-1]], dim=-1)
    C = torch.sum((T * A).unsqueeze(-1) * c, dim=1)               # (B, 3)
    return C


# ---------------------------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------------------------
def load_dataset(json_path, img_root, device):
    """
    Charge toutes les images + poses en mémoire GPU.
    Returns:
        images   : (N, H, W, 3) float32 tensor on device
        alphas   : (N, H, W)    float32 tensor on device
        matrices : (N, 4, 4)    float32 tensor on device
        f        : float
    """
    with open(json_path) as fp:
        data = json.load(fp)

    # focale
    f_val = None

    imgs, alphas, mats = [], [], []
    for frame in data["frames"]:
        path = f"{img_root}/{frame['file_path']}.png"
        raw  = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
        if f_val is None:
            H, W = raw.shape[:2]
            f_val = W / (2.0 * np.tan(data["camera_angle_x"] / 2.0))

        rgb_np   = raw[:, :, :3]
        alpha_np = raw[:, :, 3]
        img_np   = rgb_np * alpha_np[:, :, None] + (1.0 - alpha_np[:, :, None]) # Fond blanc
        # img_np = rgb_np * alpha_np[:, :, None] # Fond noir


        imgs.append(img_np)
        alphas.append(alpha_np)
        mats.append(np.array(frame["transform_matrix"], dtype=np.float32))

    images   = torch.tensor(np.stack(imgs),   dtype=torch.float32, device=device)
    alphas_t = torch.tensor(np.stack(alphas), dtype=torch.float32, device=device)
    matrices = torch.tensor(np.stack(mats),   dtype=torch.float32, device=device)
    return images, alphas_t, matrices, f_val


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------
def train(json_path, img_root, n_iterations, batch_size, N_samples,
          t_near, t_far, render_every=5000):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # --- données entièrement en GPU ---
    images, alphas, matrices, f = load_dataset(json_path, img_root, device)
    N_imgs, H, W, _ = images.shape
    print(f"Loaded {N_imgs} images  {H}×{W}  f={f:.1f}")

    model     = MLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    for i in range(n_iterations):
        model.train()

        # --- choisir une image aléatoire ---
        idx = torch.randint(N_imgs, (1,)).item()
        img = images[idx]                          # (H, W, 3)
        alpha = alphas[idx]                        # (H, W)
        T = matrices[idx]                          # (4, 4)

        # --- rayons ---
        Dw, ow = get_rays(H, W, f, T, device)     # (H*W, 3), (3,)

        # --- filtrer les pixels non-transparents ---
        valid = (alpha.reshape(-1) > 0.1).nonzero(as_tuple=True)[0]
        # perm  = valid[torch.randperm(len(valid), device=device)[:batch_size]]
        perm = torch.randperm(H*W, device=device)[:batch_size]

        Dw_batch  = Dw[perm]                      # (B, 3)
        img_batch = img.reshape(-1, 3)[perm]      # (B, 3)

        # --- sampling ---
        P, delta = sample_points(Dw_batch, ow, t_near, t_far, N_samples, device)

        # --- positional encoding ---
        theta = torch.arccos(Dw_batch[:, 2].clamp(-1, 1))
        phi   = torch.atan2(Dw_batch[:, 1], Dw_batch[:, 0])
        angles = torch.stack([theta, phi], dim=-1)            # (B, 2)

        theta_rep = theta.unsqueeze(1).expand(-1, N_samples).reshape(-1, 1)
        phi_rep   = phi.unsqueeze(1).expand(-1, N_samples).reshape(-1, 1)
        P_flat    = P.reshape(-1, 3)                          # (B*N, 3)

        x = torch.cat([P_flat, theta_rep, phi_rep], dim=-1)   # (B*N, 5)
        x = positional_encoding(x, L)                         # (B*N, 100)

        # --- MLP ---
        rgb, sigma = model(x)
        rgb   = rgb.reshape(batch_size, N_samples, 3)
        sigma = sigma.reshape(batch_size, N_samples)

        # --- volume rendering ---
        C = volume_rendering(rgb, sigma, delta)

        # --- loss ---
        loss = torch.mean((C - img_batch) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            print(f"iter {i:6d}  loss {loss.item():.5f}")

        if i % render_every == 0:
            render_image(model, matrices[0], f, H, W, N_samples,
                         t_near, t_far, batch_size, device, f"render_{i:06d}.png")
        
        if i % 10000 == 0:
            torch.save(model.state_dict(), f"model_{i:06d}.pth")

    torch.save(model.state_dict(), "model.pth")
    return model, device, f, matrices


# ---------------------------------------------------------------------------
# RENDER
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_image(model, T, f, H, W, N_samples, t_near, t_far,
                 batch_size, device, save_path="render.png"):
    model.eval()
    Dw, ow = get_rays(H, W, f, T, device)
    _, delta = sample_points(Dw[:1], ow, t_near, t_far, N_samples, device)

    all_C = []
    for start in range(0, H * W, batch_size):
        Dw_b = Dw[start:start + batch_size]
        P, _ = sample_points(Dw_b, ow, t_near, t_far, N_samples, device)

        theta = torch.arccos(Dw_b[:, 2].clamp(-1, 1))
        phi   = torch.atan2(Dw_b[:, 1], Dw_b[:, 0])

        B = Dw_b.shape[0]
        theta_rep = theta.unsqueeze(1).expand(-1, N_samples).reshape(-1, 1)
        phi_rep   = phi.unsqueeze(1).expand(-1, N_samples).reshape(-1, 1)
        P_flat    = P.reshape(-1, 3)

        x = torch.cat([P_flat, theta_rep, phi_rep], dim=-1)
        x = positional_encoding(x, L)

        rgb, sigma = model(x)
        rgb   = rgb.reshape(B, N_samples, 3)
        sigma = sigma.reshape(B, N_samples)
        C     = volume_rendering(rgb, sigma, delta)
        all_C.append(C)

    img = torch.cat(all_C, dim=0).reshape(H, W, 3).clamp(0, 1).cpu().numpy()
    plt.imsave(save_path, img)
    print(f"Saved {save_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    JSON_PATH = "Images/mic/transforms_train.json"
    IMG_ROOT  = "Images/mic"

    model, device, f, matrices = train(
        json_path    = JSON_PATH,
        img_root     = IMG_ROOT,
        n_iterations = 500000,
        batch_size   = 1024,
        N_samples    = 128,
        t_near       = 0.5,
        t_far        = 6.0,
        render_every = 20000,
    )

    render_image(model, matrices[0], f, 800, 800, 64, 0.5, 6.0, 1024, device, "final_render.png")