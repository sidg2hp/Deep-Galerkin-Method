"""
Experiment: American Option Pricing with Free Boundary (Section 4.1)
═══════════════════════════════════════════════════════════════════
Multi-dimensional Black-Scholes with early exercise.
Penalty approach: V ≥ payoff enforced via mean(max(payoff−V,0)²).

Generates:
  - Fig 2: Error contours (absolute & percent)
  - Fig 3: Mean error vs time
  - Table 1: Results across dimensions (20, 50, 100, 200)
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from config.config import get_config
from models.dgm_network import DGMNetwork
from pde.american_option import AmericanOption
from training.trainer import DGMTrainer
from utils.device import get_device
from utils.plotting import (plot_loss_history,
                            plot_american_error_contour,
                            plot_american_mean_error,
                            generate_american_table)


def run_single_american(spatial_dim, device, n_iterations=None):
    """Train American option for a single dimensionality."""
    cfg = get_config("american_option")
    if n_iterations:
        cfg.n_iterations = n_iterations
    cfg.spatial_dim = spatial_dim

    torch.manual_seed(cfg.seed)

    pde = AmericanOption(
        spatial_dim=cfg.spatial_dim,
        r=cfg.r, sigma=cfg.sigma, K=cfg.K, T=cfg.T,
        S_lo=cfg.S_lo, S_hi=cfg.S_hi,
        penalty_weight=cfg.penalty_weight,
    )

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

    print(f"\n{'='*60}")
    print(f"[AmOpt] Training {spatial_dim}-D American option")
    print(f"{'='*60}")

    trainer = DGMTrainer(model, pde, cfg, device)

    start_time = time.time()
    loss_history = trainer.train(
        n_iterations=cfg.n_iterations,
        checkpoint_dir=f"results/american_option/{spatial_dim}d"
    )
    training_time = time.time() - start_time

    return model, pde, loss_history, training_time


def compute_american_errors(model, pde, device, n_samples=2000):
    """Compute error statistics for the trained model."""
    model.eval()
    d = pde.spatial_dim

    with torch.no_grad():
        t_eval = torch.rand(n_samples, 1, device=device) * pde.T
        x_lo, x_hi = pde.domain_bounds()
        x_eval = x_lo.to(device) + (x_hi.to(device) - x_lo.to(device)) * torch.rand(
            n_samples, d, device=device
        )
        tx = torch.cat([t_eval, x_eval], dim=1)
        v_dgm = model(tx)
        payoff = pde.payoff(x_eval)

        # Errors in exercise region (payoff > 0)
        mask = (payoff > 0.01).squeeze()
        if mask.sum() > 0:
            abs_err = torch.abs(v_dgm[mask] - payoff[mask])
            pct_err = abs_err / (payoff[mask] + 1e-8) * 100.0
            return {
                'mean_abs_error': abs_err.mean().item(),
                'mean_pct_error': pct_err.mean().item(),
                'max_abs_error': abs_err.max().item(),
            }

    return {'mean_abs_error': 0.0, 'mean_pct_error': 0.0, 'max_abs_error': 0.0}


def run_american_option(n_iterations=None, spatial_dim=None):
    """
    Run the American option experiment.

    If spatial_dim is specified, runs a single experiment.
    Otherwise, runs the multi-dimensional sweep for Table 1.
    """
    device = get_device()

    if spatial_dim:
        # Single dimension run
        model, pde, loss_history, t_train = run_single_american(
            spatial_dim, device, n_iterations
        )

        # Plots
        save_dir = f"results/american_option/{spatial_dim}d"
        plot_loss_history(loss_history,
                          save_path=f"{save_dir}/loss.png",
                          title=f"American Option ({spatial_dim}-D) — Training Loss")

        # Fig 2: Error contours
        plot_american_error_contour(model, pde,
                                    save_path=f"{save_dir}/fig2_error_contour.png",
                                    title=f"American Option ({spatial_dim}-D) — Error Contours (Fig. 2)")

        # Fig 3: Mean error vs time
        plot_american_mean_error(model, pde,
                                 save_path=f"{save_dir}/fig3_mean_error.png",
                                 title=f"American Option ({spatial_dim}-D) — Mean Error (Fig. 3)")

        return model, loss_history

    else:
        # Multi-dimensional sweep for Table 1
        dims = [20, 50, 100, 200]
        table_results = {}

        for d in dims:
            # Adjust iterations for higher dims
            n_iter = n_iterations or (50000 if d <= 50 else 80000)

            model, pde, loss_history, t_train = run_single_american(
                d, device, n_iter
            )

            # Error stats
            errors = compute_american_errors(model, pde, device)
            table_results[d] = {
                'final_loss': loss_history[-1]['total'],
                'mean_abs_error': errors['mean_abs_error'],
                'mean_pct_error': errors['mean_pct_error'],
                'max_abs_error': errors['max_abs_error'],
                'training_time': t_train,
            }

            # Individual plots
            save_dir = f"results/american_option/{d}d"
            plot_loss_history(loss_history,
                              save_path=f"{save_dir}/loss.png",
                              title=f"American Option ({d}-D) — Training Loss")
            plot_american_error_contour(model, pde,
                                        save_path=f"{save_dir}/fig2_error_contour.png")
            plot_american_mean_error(model, pde,
                                     save_path=f"{save_dir}/fig3_mean_error.png")

        # Table 1
        generate_american_table(table_results,
                                save_path="results/american_option/table1.png")

        return table_results


if __name__ == "__main__":
    run_american_option()
