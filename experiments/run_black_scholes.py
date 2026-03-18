"""
Experiment: Black-Scholes Equation (European Call)
══════════════════════════════════════════════════
Solves:     ∂V/∂t + ½σ²S²V_SS + rSV_S − rV = 0
Terminal:   V(T,S) = max(S−K, 0)
BC:         V(t,0) = 0,  V(t,S_max) = S_max − K·exp(−r(T−t))
Exact:      Black-Scholes formula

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
from pde.black_scholes import BlackScholesEquation
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import (plot_loss_history, plot_solution_1d,
                            plot_solution_surface, plot_error_surface)


def run_black_scholes(n_iterations=None):
    """Run the Black-Scholes equation experiment."""
    device = get_device()
    cfg = get_config("black_scholes")
    if n_iterations:
        cfg.n_iterations = n_iterations

    torch.manual_seed(cfg.seed)

    pde = BlackScholesEquation(r=cfg.r, sigma=cfg.sigma, K=cfg.K,
                               T=cfg.T, S_lo=cfg.S_lo, S_hi=cfg.S_hi)

    # Define domain bounds for normalization (S_hi can be 200, so this is critical)
    input_min = torch.tensor([0.0, pde.S_lo], device=device)
    input_max = torch.tensor([pde.T, pde.S_hi], device=device)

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
        checkpoint_dir="results/black_scholes"
    )
    training_time = time.time() - start_time

    # Evaluate against exact BS formula
    error = trainer.evaluate()
    if error is not None:
        print(f"[BS] Relative L2 error: {error:.6e}")

    # Plots
    plot_loss_history(loss_history,
                      save_path="results/black_scholes/loss.png",
                      title="Black-Scholes — Training Loss")
    plot_solution_1d(model, pde,
                     t_values=[0.0, 0.25, 0.5, 0.75, 1.0],
                     save_path="results/black_scholes/solution_snapshots.png",
                     title="Black-Scholes — V(t, S) DGM vs Exact")
    plot_solution_surface(model, pde,
                          save_path="results/black_scholes/surface.png",
                          title="Black-Scholes — V(t,S)")
    plot_error_surface(model, pde,
                       save_path="results/black_scholes/error.png",
                       title="Black-Scholes — |DGM − Exact|")

    # Result info for Table 2
    result_info = {
        'dim': 1,
        'n_iterations': cfg.n_iterations,
        'final_loss': loss_history[-1]['total'],
        'rel_l2_error': error,
        'training_time': training_time,
    }

    return model, loss_history, error, result_info


if __name__ == "__main__":
    run_black_scholes()
