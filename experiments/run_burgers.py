"""
Experiment: Burgers' Equation (Section 4.2)
═══════════════════════════════════════════
Solves:  ∂u/∂t + u·∂u/∂x − ν·∂²u/∂x² = 0   on [0,1] × [−1,1]
IC:      u(0,x) = −sin(πx)
BC:      u(t,−1) = u(t,1) = 0

Generates:
  - Fig 4: Solution surface + time slices
  - Fig 5: General solution for different viscosities
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import torch
from config.config import get_config
from models.dgm_network import DGMNetwork
from pde.burgers_equation import BurgersEquation
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import (plot_loss_history,
                            plot_burgers_solution,
                            plot_burgers_general_solution)


def run_burgers(n_iterations=None):
    """Run the Burgers' equation experiment with Fig 4 & 5."""
    device = get_device()
    cfg = get_config("burgers")
    if n_iterations:
        cfg.n_iterations = n_iterations

    torch.manual_seed(cfg.seed)

    pde = BurgersEquation(nu=cfg.nu, T=cfg.T,
                          x_lo=cfg.x_lo, x_hi=cfg.x_hi)

    # Define domain bounds for normalization
    input_min = torch.tensor([0.0, pde.x_lo_val], device=device)
    input_max = torch.tensor([pde.T, pde.x_hi_val], device=device)

    model = DGMNetwork(
        input_dim=pde.input_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        input_min=input_min,
        input_max=input_max,
    )

    trainer = DGMTrainer(model, pde, cfg, device)
    loss_history = trainer.train(
        n_iterations=cfg.n_iterations,
        checkpoint_dir="results/burgers"
    )

    # Loss plot
    plot_loss_history(loss_history, save_path="results/burgers/loss.png",
                      title="Burgers' Equation — Training Loss")

    # Fig 4: Solution surface + time slices
    plot_burgers_solution(model, pde,
                          save_path="results/burgers/fig4_solution.png",
                          title="Burgers' Equation — Solution (Fig. 4)")

    # ── Fig 5: General solution for different viscosities ──
    # Train additional models for different ν values
    nu_values = [0.1, 0.01 / math.pi, 0.001]
    models_and_nus = [(model, cfg.nu)]  # Include the already-trained model

    for nu_val in nu_values:
        if abs(nu_val - cfg.nu) < 1e-10:
            continue  # Already trained

        print(f"\n[Burgers] Training for ν = {nu_val:.4f}...")
        cfg_v = get_config("burgers", nu=nu_val)
        if n_iterations:
            cfg_v.n_iterations = n_iterations

        pde_v = BurgersEquation(nu=nu_val, T=cfg.T,
                                x_lo=cfg.x_lo, x_hi=cfg.x_hi)
        model_v = DGMNetwork(
            input_dim=pde_v.input_dim,
            hidden_dim=cfg_v.hidden_dim,
            n_layers=cfg_v.n_layers,
            input_min=input_min,
            input_max=input_max,
        )
        trainer_v = DGMTrainer(model_v, pde_v, cfg_v, device)
        trainer_v.train(n_iterations=cfg_v.n_iterations)
        models_and_nus.append((model_v, nu_val))

    # Sort by nu for consistent ordering
    models_and_nus.sort(key=lambda x: x[1], reverse=True)

    plot_burgers_general_solution(
        models_and_nus, BurgersEquation,
        t_plot=0.5,
        save_path="results/burgers/fig5_general_solution.png",
        title="Burgers — Solution for Different ν (Fig. 5)"
    )

    return model, loss_history


if __name__ == "__main__":
    run_burgers()
