import os
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from bin.nerf_utils import load_dataset, load_models


def evaluate(ckpt_path, test_path, imgs_test_Path, run_name,
             t_near, t_far, N_c=64, N_f=128, L_xyz=10, L_dir=4, device=None):

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    os.makedirs(f"{run_name}/eval", exist_ok=True)

    # ------------------------------------------------------------------ #
    # Chargement modèles + dataset test
    # ------------------------------------------------------------------ #
    coarse_mlp, fine_mlp = load_models(ckpt_path, L_xyz=L_xyz, L_dir=L_dir, device=device)
    images_te, matrices_te, f, H, W = load_dataset(test_path, imgs_test_Path, device)
    N_test = images_te.shape[0]

    mse_list  = []
    psnr_list = []

    print(f"Evaluation sur {N_test} vues test...")
    for i in tqdm(range(N_test)):
        ro, rd = get_rays(H, W, f, matrices_te[i], device)

        with torch.no_grad():
            img_pred = render_image(coarse_mlp, fine_mlp, ro, rd,
                                    t_near, t_far, N_c, N_f,
                                    H, W, device, save_path=None)

        if isinstance(img_pred, torch.Tensor):
            img_pred = img_pred.cpu()
        else:
            img_pred = torch.tensor(img_pred)

        img_gt = images_te[i].cpu()   # (H, W, 3)

        # MSE + PSNR
        mse  = F.mse_loss(img_pred, img_gt).item()
        psnr = -10.0 * np.log10(mse + 1e-10)
        mse_list.append(mse)
        psnr_list.append(psnr)

        # Sauvegarde comparaison côte à côte
        pred_np = (np.clip(img_pred.numpy(), 0, 1) * 255).astype(np.uint8)
        gt_np   = (np.clip(img_gt.numpy(),   0, 1) * 255).astype(np.uint8)

        comparison = np.concatenate([gt_np, pred_np], axis=1)  # (H, W*2, 3)
        cv2.imwrite(f"{run_name}/eval/view_{i:03d}_mse{mse:.4f}_psnr{psnr:.2f}.png",
                    cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))

    # ------------------------------------------------------------------ #
    # Résumé
    # ------------------------------------------------------------------ #
    mean_mse  = np.mean(mse_list)
    mean_psnr = np.mean(psnr_list)
    print(f"\n{'='*40}")
    print(f"MSE  moyenne : {mean_mse:.5f}")
    print(f"PSNR moyen   : {mean_psnr:.2f} dB")
    print(f"{'='*40}")

    # ------------------------------------------------------------------ #
    # Graphe PSNR par vue
    # ------------------------------------------------------------------ #
    plt.figure(figsize=(10, 4))
    plt.bar(range(N_test), psnr_list, color='steelblue')
    plt.axhline(mean_psnr, color='red', linestyle='--', label=f"Moyenne : {mean_psnr:.2f} dB")
    plt.xlabel("Vue test")
    plt.ylabel("PSNR (dB)")
    plt.title("PSNR par vue test")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{run_name}/eval/psnr_chart.png")
    plt.close()
    print(f"Graphe sauvegardé : {run_name}/eval/psnr_chart.png")

    return mean_mse, mean_psnr


if __name__ == "__main__":
    evaluate(
        ckpt_path="myrun/ckpts/checkpoint_final.pth",
        test_path="data/transforms_test.npz",
        imgs_test_Path="data/",
        run_name="myrun",
        t_near=2.0, t_far=6.0,
    )