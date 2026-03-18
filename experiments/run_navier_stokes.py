"""
Experiment: 2D Incompressible Navier-Stokes
═══════════════════════════════════════════
Momentum:    u_t + (u·∇)u = −∇p + ν·Δu
Continuity:  ∇·u = 0
Validation:  Kovasznay flow (Re = 40)
Uses 3 DGM networks for (u, v, p).

Generates: loss curve, DGM vs exact comparison for Table 2.
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from config.config import get_config
from models.dgm_network import DGMNetwork
from pde.navier_stokes import NavierStokesEquation
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import plot_loss_history


def run_navier_stokes(n_iterations=None):
    """Run the 2D Navier-Stokes experiment."""
    device = get_device()
    cfg = get_config("navier_stokes")
    if n_iterations:
        cfg.n_iterations = n_iterations

    torch.manual_seed(cfg.seed)

    pde = NavierStokesEquation(
        nu=cfg.nu, T=cfg.T,
        x_lo=cfg.x_lo, x_hi=cfg.x_hi,
        y_lo=cfg.y_lo, y_hi=cfg.y_hi,
    )

    # Define domain bounds for normalization
    input_min = torch.tensor([0.0, pde.x_lo_val, pde.y_lo_val], device=device)
    input_max = torch.tensor([pde.T, pde.x_hi_val, pde.y_hi_val], device=device)

    u_net = DGMNetwork(input_dim=pde.input_dim,
                       hidden_dim=cfg.hidden_dim,
                       n_layers=cfg.n_layers,
                       input_min=input_min,
                       input_max=input_max)
    v_net = DGMNetwork(input_dim=pde.input_dim,
                       hidden_dim=cfg.hidden_dim,
                       n_layers=cfg.n_layers,
                       input_min=input_min,
                       input_max=input_max)
    p_net = DGMNetwork(input_dim=pde.input_dim,
                       hidden_dim=cfg.hidden_dim,
                       n_layers=cfg.n_layers,
                       input_min=input_min,
                       input_max=input_max)

    print(f"[NS] Re = {pde.Re:.1f}")
    print(f"[NS] ν = {pde.nu}")
    print(f"[NS] Kovasznay λ = {pde.lam:.4f}")

    trainer = DGMTrainer([u_net, v_net, p_net], pde, cfg, device)

    start_time = time.time()
    loss_history = trainer.train(
        n_iterations=cfg.n_iterations,
        checkpoint_dir="results/navier_stokes"
    )
    training_time = time.time() - start_time

    # Evaluate
    error = trainer.evaluate()
    if error is not None:
        print(f"[NS] Relative L2 error (u,v,p): {error:.6e}")

    # Plots
    plot_loss_history(loss_history,
                      save_path="results/navier_stokes/loss.png",
                      title="Navier-Stokes (2D) — Training Loss")

    # Result info for Table 2
    result_info = {
        'dim': 2,
        'n_iterations': cfg.n_iterations,
        'final_loss': loss_history[-1]['total'],
        'rel_l2_error': error,
        'training_time': training_time,
    }

    return (u_net, v_net, p_net), loss_history, error, result_info


if __name__ == "__main__":
    run_navier_stokes()
