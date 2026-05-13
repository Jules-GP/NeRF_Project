import os
import torch
import numpy as np
import imageio
from tqdm import tqdm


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
        coarse_mlp.load_state_dict(ckpt)

    coarse_mlp.eval()
    fine_mlp.eval()
    return coarse_mlp, fine_mlp


def render_video(ckpt_path, H, W, f, run_name,
                 t_near, t_far, N_c=64, N_f=128, L_xyz=10, L_dir=4,
                 n_frames=60, H_out=400, W_out=400, fps=24, radius=4.0, device=None):

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    os.makedirs(f"{run_name}/videos", exist_ok=True)

    coarse_mlp, fine_mlp = load_models(ckpt_path, L_xyz=L_xyz, L_dir=L_dir, device=device)

    f_out = f * (W_out / W)

    # ------------------------------------------------------------------ #
    # Trajectoire circulaire
    # ------------------------------------------------------------------ #
    def pose_spherical(theta, phi, radius):
        def rot_x(p):
            return torch.tensor([
                [1,         0,          0, 0],
                [0, np.cos(p), -np.sin(p), 0],
                [0, np.sin(p),  np.cos(p), 0],
                [0,         0,          0, 1]
            ], dtype=torch.float32)

        def rot_y(t):
            return torch.tensor([
                [ np.cos(t), 0, np.sin(t), 0],
                [          0, 1,         0, 0],
                [-np.sin(t), 0, np.cos(t), 0],
                [          0, 0,         0, 1]
            ], dtype=torch.float32)

        c2w = rot_y(theta) @ rot_x(phi)
        c2w[:3, 3] = c2w[:3, :3] @ torch.tensor([0, 0, radius], dtype=torch.float32)
        return c2w.to(device)

    # ------------------------------------------------------------------ #
    # Rendu des frames
    # ------------------------------------------------------------------ #
    frames = []
    thetas = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    phi    = -30.0 * np.pi / 180

    print(f"Rendu {n_frames} frames à {W_out}x{H_out}...")
    for theta in tqdm(thetas):
        c2w = pose_spherical(theta, phi, radius)
        ro, rd = get_rays(H_out, W_out, f_out, c2w, device)

        with torch.no_grad():
            img = render_image(coarse_mlp, fine_mlp, ro, rd,
                               t_near, t_far, N_c, N_f,
                               H_out, W_out, device, save_path=None)

        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()

        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        frames.append(img)

    # ------------------------------------------------------------------ #
    # Sauvegarde MP4
    # ------------------------------------------------------------------ #
    out_path = f"{run_name}/videos/render.mp4"
    imageio.mimwrite(out_path, frames, fps=fps, quality=8)
    print(f"Vidéo sauvegardée : {out_path}")


if __name__ == "__main__":
    render_video(
        ckpt_path="myrun/ckpts/checkpoint_final.pth",
        H=800, W=800, f=1111.0,
        run_name="myrun",
        t_near=2.0, t_far=6.0,
        n_frames=60,
        H_out=400, W_out=400,
        fps=24,
        radius=4.0,
    )