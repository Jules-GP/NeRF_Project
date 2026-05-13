import torch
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

z = torch.linspace(2, 6, 64).expand(4, -1)  # 4 rayons, 64 coarse
weights = torch.zeros(4, 64)
weights[:, 30:35] = 1.0  # masse concentrée au milieu

# copie ta fonction sample_pdf ici puis :
z_f = sample_pdf(z, weights, 128, "cpu", perturb=True)
print("z_f mean per ray:", z_f.mean(dim=-1))
print("z_f should be around z[30:35] mean =", z[0, 30:35].mean().item())