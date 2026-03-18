"""
Experiment: Hamilton-Jacobi-Bellman Equation (Section 4.3)
═════════════════════════════════════════════════════════
Solves:     ∂u/∂t + Δu − λ·‖∇u‖² = 0   in 21 dimensions
Terminal:   u(T,x) = ln((1 + ‖x‖²) / 2)
Exact:      Hopf-Cole MC estimate

Generates:
  - Fig 6: Convergence + DGM vs exact scatter
  - Fig 7: Error analysis (mean rel error vs time + histogram)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from config.config import get_config
from models.dgm_network import DGMNetwork
from pde.hjb_equation import HJBEquation
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import (plot_loss_history,
                            plot_hjb_convergence,
                            plot_hjb_error)


def run_hjb(n_iterations=None):
    """Run the 21-D HJB equation experiment with Fig 6 & 7."""
    device = get_device()
    cfg = get_config("hjb")
    if n_iterations:
        cfg.n_iterations = n_iterations

    torch.manual_seed(cfg.seed)

    pde = HJBEquation(spatial_dim=cfg.spatial_dim, lam=cfg.lam,
                      T=cfg.T, x_lo=cfg.x_lo, x_hi=cfg.x_hi)

    # Define domain bounds for normalization
    input_min = torch.cat([torch.tensor([0.0]), pde.domain_bounds()[0]]).to(device)
    input_max = torch.cat([torch.tensor([pde.T]), pde.domain_bounds()[1]]).to(device)

    model = DGMNetwork(
        input_dim=pde.input_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        input_min=input_min,
        input_max=input_max,
    )

    print(f"[HJB] Spatial dim: {pde.spatial_dim}")
    print(f"[HJB] Input dim:   {pde.input_dim}")
    print(f"[HJB] λ = {pde.lam}")

    trainer = DGMTrainer(model, pde, cfg, device)
    loss_history = trainer.train(
        n_iterations=cfg.n_iterations,
        checkpoint_dir="results/hjb"
    )

    # Evaluate
    print("[HJB] Evaluating against MC exact solution (1000 points)...")
    error = trainer.evaluate(n_eval=1000)
    if error is not None:
        print(f"[HJB] Relative L2 error: {error:.6e}")

    # Loss plot
    plot_loss_history(loss_history, save_path="results/hjb/loss.png",
                      title="HJB Equation (21-D) — Training Loss")

    # Fig 6: Convergence + DGM vs exact scatter
    plot_hjb_convergence(loss_history, model, pde,
                         n_eval=500,
                         save_path="results/hjb/fig6_convergence.png",
                         title="HJB Equation (21-D) — Convergence (Fig. 6)")

    # Fig 7: Error analysis
    plot_hjb_error(model, pde,
                   n_t=20, n_samples=200,
                   save_path="results/hjb/fig7_error.png",
                   title="HJB Equation (21-D) — Error Analysis (Fig. 7)")

    return model, loss_history, error


if __name__ == "__main__":
    run_hjb()
