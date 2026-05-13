import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import cv2
import torch
import matplotlib.pyplot as plt
print(torch.cuda.is_available())

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 64)   # 5 entrées : x,y,z,θ,φ
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 4)   # 4 sorties : R,G,B,σ

    def forward(self, x):
        x = self.fc1(x)        # passe dans la couche 1
        x = F.relu(x)          # activation
        x = self.fc2(x)        # passe dans la couche 2
        x = F.relu(x)
        x = self.fc3(x)        # passe dans la couche 2
        x = F.relu(x)
        x = self.fc4(x)        # passe dans la couche 2
        rgb = F.sigmoid(x[:, :3])
        sigma = F.softplus(x[:, 3])
        return rgb, sigma

def volume_rendering(c, sigma, delta):
    A = torch.ones_like(sigma) - torch.exp(-sigma*delta.reshape(1,delta.shape[0]))
    T = torch.cumprod(1-A, dim=-1)
    T = torch.cat([torch.ones((T.shape[0], 1), device=T.device), T[:, :-1]], dim=-1)
    C = torch.sum((T*A).reshape(*T.shape, 1) * c, dim=1)
    # print("T mean:", T.mean().item())
    # print("poids T*A sum:", (T*A).sum(dim=1).mean().item())

    return C

def get_rays(H, W, f, T):
    """
    à utiliser pour les matrices de transformation Monde -> Caméra (Open CV)
    """
    cx = W//2
    cy = H//2

    R = T[:3, :3]
    t = T[:3,-1]

    uu, vv = np.meshgrid(np.arange(W), np.arange(H))

    Dcam = np.stack([(uu - cx)/f, (vv - cy)/f, np.ones_like(uu)], axis=-1)
    Dcam = Dcam.reshape(W*H, 3)

    Dw = Dcam@R
    Dw = Dw / np.linalg.norm(Dw, axis=-1, keepdims=True)
    ow = -R.T@t

    return Dw, ow

def get_rays2(H, W, f, T):
    """
    à utiliser pour les matrices de transformation Camera -> Monde
    """
    cx = W//2
    cy = H//2

    R = T[:3, :3]
    t = T[:3,-1]

    uu, vv = np.meshgrid(np.arange(W), np.arange(H))

    Dcam = np.stack([(uu - cx)/f, (vv - cy)/f, np.ones_like(uu)], axis=-1)
    Dcam = Dcam.reshape(W*H, 3)

    Dw = Dcam@R.T
    Dw = Dw / np.linalg.norm(Dw, axis=-1, keepdims=True)
    ow = t

    return Dw, ow

def sample_points(Directions, origin, t_near, t_far, N):
    Directions = Directions.reshape(Directions.shape[0], 1, 3)
    t = np.linspace(t_near, t_far, N)
    delta = np.concatenate([np.diff(t), np.array([1e10])])  # (N,)
    t = t.reshape(1, N, 1)
    P = origin + t * Directions
    return P, delta


def train(npz_path, n_iterations, batch_size, N_samples, t_near, t_far):
    data = np.load(f"{npz_path}/dataset_train.npz", allow_pickle=True)
    f = data["f"]
    matrices = data["matrices"]
    paths = data["paths"]

    # print(matrices[:, :3, 3])  # positions des caméras (colonne de translation)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(next(model.parameters()).device)
    for i in range(n_iterations):
        idx = random.randint(0, len(paths)-1)
        path = paths[idx]
        T = matrices[idx]

        img_raw = cv2.imread(f"{npz_path}/{path}.png", cv2.IMREAD_UNCHANGED)
        img = img_raw / 255.0
        rgb = img[:, :, :3]
        alpha = img[:, :, 3:4]
        img = rgb * alpha + (1 - alpha)  # fond blanc
        # print(img.min(), img.max())

        H, W, _ = img.shape
        Dw, ow = get_rays2(H, W, f, T)
        img_flat = img.reshape(H*W, 3)
        alpha_flat = alpha.reshape(H*W)
        # seulement les pixels avec alpha > 0.1
        valid = alpha_flat > 0.1
        valid_indices = np.where(valid)[0]
        indices = np.random.choice(valid_indices, batch_size, replace=False)
        # indices = np.random.choice(H*W, batch_size, replace=False)
        Dw_batch = Dw[indices]        # (batch_size, 3)
        img_flat = img.reshape(H*W, 3)
        img_batch = img_flat[indices]

        P, delta = sample_points(Dw_batch, ow, t_near, t_far, N_samples)
        P_flat = P.reshape(batch_size * N_samples, 3)

        theta = np.arccos(Dw_batch[:, 2])   # (batch_size,)
        phi = np.arctan2(Dw_batch[:, 1], Dw_batch[:, 0])  # (batch_size,)
        theta_rep = np.repeat(theta, N_samples)  # (batch_size * N_samples,)
        phi_rep = np.repeat(phi, N_samples)


        x = np.concatenate([P_flat, theta_rep[:, None], phi_rep[:, None]], axis=-1)
        x = torch.tensor(x, dtype=torch.float32)
        x = x.to(device)
        rgb, sigma = model(x)

        # print("rgb mean:", rgb.mean().item())
        # print("sigma mean:", sigma.mean().item(), "max:", sigma.max().item())

        rgb = rgb.reshape(batch_size, N_samples, 3)
        sigma = sigma.reshape(batch_size, N_samples)
        delta = torch.tensor(delta, dtype=torch.float32)
        delta = delta.to(device)
        C = volume_rendering(rgb, sigma, delta)
        # print("C mean:", C.mean().item(), "min:", C.min().item(), "max:", C.max().item())

        img_batch = torch.tensor(img_batch, dtype=torch.float32)
        img_batch = img_batch.to(device)

        loss = torch.mean((C - img_batch) ** 2)

        optimizer.zero_grad()   # remet les gradients à zéro
        loss.backward()         # calcule les gradients
        optimizer.step() 
        if i % 100 == 0:
            print(f"iteration {i}, loss : {loss.item()}")
        if i % 5000 == 0:
            render_image(model, matrices[0], f, 800, 800, N_samples, t_near, t_far, 1024, device)
    torch.save(model.state_dict(), "model.pth")

    return model, device

def render_image(model, T, f, H, W, N_samples, t_near, t_far, batch_size, device):
    model.eval()
    with torch.no_grad():
        Dw, ow = get_rays2(H, W, f, T)
        P, delta = sample_points(Dw, ow, t_near, t_far, N_samples)
        
        all_rgb = []
        for i in range(0, H*W, batch_size):
            Dw_batch = Dw[i:i+batch_size]
            P_batch = P[i:i+batch_size]
            P_flat = P_batch.reshape(-1, 3)
            
            theta = np.arccos(Dw_batch[:, 2])
            phi = np.arctan2(Dw_batch[:, 1], Dw_batch[:, 0])
            theta_rep = np.repeat(theta, N_samples)
            phi_rep = np.repeat(phi, N_samples)
            
            x = np.concatenate([P_flat, theta_rep[:, None], phi_rep[:, None]], axis=-1)
            x = torch.tensor(x, dtype=torch.float32).to(device)
            rgb, sigma = model(x)
            
            rgb = rgb.reshape(-1, N_samples, 3)
            sigma = sigma.reshape(-1, N_samples)
            delta_t = torch.tensor(delta, dtype=torch.float32).to(device)
            C = volume_rendering(rgb, sigma, delta_t)
            all_rgb.append(C.cpu().numpy())
        
        img = np.concatenate(all_rgb, axis=0).reshape(H, W, 3)
        img = np.clip(img, 0, 1)
        
        plt.imshow(img)
        plt.savefig("render.png")
        plt.show()

if __name__ == "__main__":
    path = "Images/mic"
    model, device = train(path, 50000, 1024, 64, 0.5, 6.0)
    data = np.load(f"{path}/dataset_train.npz", allow_pickle=True)
    f = data["f"]
    matrices = data["matrices"]
    paths = data["paths"]
    T = matrices[0]  # première pose du dataset
    render_image(model, T, f, 800, 800, 64, 0.5, 6.0, 1024, device)