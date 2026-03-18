"""
Experiment: Heat Equation
═════════════════════════
Solves:  ∂u/∂t = ν · ∂²u/∂x²   on [0,1] × [0,1]
IC:      u(0,x) = sin(πx)
BC:      u(t,0) = u(t,1) = 0
Exact:   u(t,x) = exp(−νπ²t) sin(πx)

Generates: solution snapshots, surface, error heatmap,
           DGM vs exact comparison for Table 2.
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from config.config import get_config
from models.dgm_network import DGMNetwork
from pde.heat_equation import HeatEquation
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import (plot_loss_history, plot_solution_1d,
                            plot_solution_surface, plot_error_surface)


def run_heat_equation(n_iterations=None):
    """Run the heat equation experiment."""
    device = get_device()
    cfg = get_config("heat")
    if n_iterations:
        cfg.n_iterations = n_iterations

    torch.manual_seed(cfg.seed)

    pde = HeatEquation(nu=cfg.nu, T=cfg.T, x_lo=cfg.x_lo, x_hi=cfg.x_hi)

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

    start_time = time.time()
    loss_history = trainer.train(
        n_iterations=cfg.n_iterations,
        checkpoint_dir="results/heat"
    )
    training_time = time.time() - start_time

    # Evaluate
    error = trainer.evaluate()
    if error is not None:
        print(f"[Heat] Relative L2 error: {error:.6e}")

    # Plots
    plot_loss_history(loss_history, save_path="results/heat/loss.png",
                      title="Heat Equation — Training Loss")
    plot_solution_1d(model, pde, t_values=[0.0, 0.25, 0.5, 0.75, 1.0],
                     save_path="results/heat/solution_snapshots.png",
                     title="Heat Equation — DGM vs Exact")
    plot_solution_surface(model, pde, save_path="results/heat/surface.png",
                          title="Heat Equation — u(t,x)")
    plot_error_surface(model, pde, save_path="results/heat/error.png",
                       title="Heat Equation — |DGM − Exact|")

    # Return info for Table 2
    result_info = {
        'dim': 1,
        'n_iterations': cfg.n_iterations,
        'final_loss': loss_history[-1]['total'],
        'rel_l2_error': error,
        'training_time': training_time,
    }

    return model, loss_history, error, result_info


if __name__ == "__main__":
    run_heat_equation()
