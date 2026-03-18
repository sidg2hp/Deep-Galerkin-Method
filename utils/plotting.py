"""
Plotting utilities for DGM experiments.

Provides paper-specific figure reproduction for arXiv:1708.07469v5:
  - Fig 2: American option error contours (absolute & percent)
  - Fig 3: American option mean error vs time
  - Fig 4: Burgers solution surface + time slices vs reference
  - Fig 5: Burgers general solution (parameterized viscosities)
  - Fig 6: HJB convergence + solution comparison
  - Fig 7: HJB error analysis
  - Table 1 & 2: Error statistics across dimensions/PDEs

Also includes generic utilities:
  - Loss curves, solution snapshots, surface plots, error heatmaps
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from typing import List, Dict, Optional, Tuple
import os
import json

# Use non-interactive backend if no display
matplotlib.use('Agg')

# Publication-quality defaults
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'figure.dpi': 150,
})


def _ensure_dir(path):
    """Create directory for save_path if needed."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# GENERIC UTILITIES
# ══════════════════════════════════════════════════════════════

def plot_loss_history(loss_history: List[Dict[str, float]],
                      save_path: Optional[str] = None,
                      title: str = "DGM Training Loss"):
    """Plot training loss curves (log scale)."""
    iters = [d['iteration'] for d in loss_history]
    total = [d['total'] for d in loss_history]
    interior = [d['interior'] for d in loss_history]
    boundary = [d['boundary'] for d in loss_history]
    initial = [d['initial'] for d in loss_history]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.semilogy(iters, total, 'k-', linewidth=2, label='Total Loss')
    ax.semilogy(iters, interior, 'b--', linewidth=1.5, label='Interior (PDE)')
    ax.semilogy(iters, boundary, 'r--', linewidth=1.5, label='Boundary')
    ax.semilogy(iters, initial, 'g--', linewidth=1.5, label='Initial/Terminal')

    penalty = [d.get('penalty', 0) for d in loss_history]
    if max(penalty) > 0:
        ax.semilogy(iters, penalty, 'm--', linewidth=1.5, label='Penalty')

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_solution_1d(model, pde, t_values: List[float],
                     n_points: int = 200,
                     save_path: Optional[str] = None,
                     title: str = "DGM Solution"):
    """Plot 1D PDE solution at different time snapshots."""
    model.eval()
    x_lo, x_hi = pde.domain_bounds()
    x_lo, x_hi = x_lo.item(), x_hi.item()
    x_plot = np.linspace(x_lo, x_hi, n_points)
    device = next(model.parameters()).device

    fig, axes = plt.subplots(1, len(t_values), figsize=(5 * len(t_values), 4))
    if len(t_values) == 1:
        axes = [axes]

    for ax, t_val in zip(axes, t_values):
        x_tensor = torch.tensor(x_plot, dtype=torch.float32, device=device).unsqueeze(1)
        t_tensor = torch.full((n_points, 1), t_val, device=device)
        tx = torch.cat([t_tensor, x_tensor], dim=1)

        with torch.no_grad():
            f_pred = model(tx).cpu().numpy().flatten()

        ax.plot(x_plot, f_pred, 'b-', linewidth=2, label='DGM')

        if pde.has_exact_solution():
            with torch.no_grad():
                f_exact = pde.exact_solution(t_tensor, x_tensor).cpu().numpy().flatten()
            ax.plot(x_plot, f_exact, 'r--', linewidth=2, label='Exact')

        ax.set_xlabel('x')
        ax.set_ylabel('u(t, x)')
        ax.set_title(f't = {t_val:.2f}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_solution_surface(model, pde,
                          n_t: int = 100, n_x: int = 100,
                          save_path: Optional[str] = None,
                          title: str = "DGM Solution Surface"):
    """Plot 3D surface of 1D PDE solution u(t, x)."""
    model.eval()
    x_lo, x_hi = pde.domain_bounds()
    x_lo, x_hi = x_lo.item(), x_hi.item()
    device = next(model.parameters()).device

    t_grid = np.linspace(0, pde.T, n_t)
    x_grid = np.linspace(x_lo, x_hi, n_x)
    T_mesh, X_mesh = np.meshgrid(t_grid, x_grid)

    t_flat = torch.tensor(T_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    x_flat = torch.tensor(X_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    tx = torch.cat([t_flat, x_flat], dim=1)

    with torch.no_grad():
        f_pred = model(tx).cpu().numpy().reshape(n_x, n_t)

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(T_mesh, X_mesh, f_pred, cmap='viridis', alpha=0.8)
    ax1.set_xlabel('t')
    ax1.set_ylabel('x')
    ax1.set_zlabel('u(t,x)')
    ax1.set_title('DGM Solution')

    ax2 = fig.add_subplot(122)
    im = ax2.pcolormesh(T_mesh, X_mesh, f_pred, cmap='viridis', shading='auto')
    ax2.set_xlabel('t')
    ax2.set_ylabel('x')
    ax2.set_title('Solution Heatmap')
    fig.colorbar(im, ax=ax2)

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_error_surface(model, pde,
                       n_t: int = 100, n_x: int = 100,
                       save_path: Optional[str] = None,
                       title: str = "DGM Error"):
    """Plot absolute error |f_DGM − u_exact| as a heatmap (1D only)."""
    if not pde.has_exact_solution():
        return

    model.eval()
    x_lo, x_hi = pde.domain_bounds()
    x_lo, x_hi = x_lo.item(), x_hi.item()
    device = next(model.parameters()).device

    t_grid = np.linspace(0, pde.T, n_t)
    x_grid = np.linspace(x_lo, x_hi, n_x)
    T_mesh, X_mesh = np.meshgrid(t_grid, x_grid)

    t_flat = torch.tensor(T_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    x_flat = torch.tensor(X_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    tx = torch.cat([t_flat, x_flat], dim=1)

    with torch.no_grad():
        f_pred = model(tx).cpu().numpy().reshape(n_x, n_t)
        f_exact = pde.exact_solution(t_flat, x_flat).cpu().numpy().reshape(n_x, n_t)

    error = np.abs(f_pred - f_exact)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(T_mesh, X_mesh, error, cmap='hot', shading='auto')
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='|DGM − Exact|')

    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


def plot_learning_rate(loss_history: List[Dict[str, float]],
                       save_path: Optional[str] = None):
    """Plot learning rate schedule over training."""
    iters = [d['iteration'] for d in loss_history]
    lrs = [d['lr'] for d in loss_history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(iters, lrs, 'b-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule (Section 3)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 2 — American Option Error Contours
# ══════════════════════════════════════════════════════════════

def plot_american_error_contour(model, pde, n_t=50, n_avg_S=50,
                                save_path=None,
                                title="American Option — Error Contours (Fig. 2)"):
    """
    Figure 2: Contour of absolute error and percent error for
    the American option PDE over (t, avg_S).

    The y-axis is the arithmetic average of asset prices
    avg_S = (1/d) Σ Sᵢ, which determines the payoff.

    Top panel:  absolute error
    Bottom panel: percent error

    Reference solution is the payoff-based lower bound and
    DGM vs continuation-region behavior.
    """
    model.eval()
    device = next(model.parameters()).device
    d = pde.spatial_dim

    # Grid over (t, avg_S)
    t_vals = np.linspace(0.0, pde.T * 0.99, n_t)
    avg_S_vals = np.linspace(pde.S_lo_val, pde.S_hi_val, n_avg_S)
    T_mesh, AvgS_mesh = np.meshgrid(t_vals, avg_S_vals)

    abs_error_grid = np.zeros_like(T_mesh)
    pct_error_grid = np.zeros_like(T_mesh)

    with torch.no_grad():
        for i in range(n_avg_S):
            for j in range(n_t):
                avg_s = avg_S_vals[i]
                t_val = t_vals[j]

                # Create d-dim point where all assets = avg_S
                t_pt = torch.full((1, 1), t_val, device=device)
                x_pt = torch.full((1, d), avg_s, device=device)
                tx_pt = torch.cat([t_pt, x_pt], dim=1)

                v_dgm = model(tx_pt).item()
                payoff = max(pde.K - avg_s, 0.0)

                # For American put, the value should be >= payoff
                # Use payoff as reference in exercise region
                ref = max(payoff, 1e-8)
                abs_err = abs(v_dgm - payoff) if payoff > 0 else abs(v_dgm)
                pct_err = abs_err / ref * 100.0 if ref > 1e-6 else 0.0

                abs_error_grid[i, j] = abs_err
                pct_error_grid[i, j] = min(pct_err, 100.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Top: absolute error
    c1 = ax1.contourf(T_mesh, AvgS_mesh, abs_error_grid, levels=20, cmap='viridis')
    fig.colorbar(c1, ax=ax1, label='Absolute Error')
    ax1.set_xlabel('t')
    ax1.set_ylabel('Average Asset Price')
    ax1.set_title('Absolute Error')

    # Bottom: percent error
    c2 = ax2.contourf(T_mesh, AvgS_mesh, pct_error_grid, levels=20, cmap='plasma')
    fig.colorbar(c2, ax=ax2, label='Percent Error (%)')
    ax2.set_xlabel('t')
    ax2.set_ylabel('Average Asset Price')
    ax2.set_title('Percent Error')

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 3 — American Option Mean Error vs Time
# ══════════════════════════════════════════════════════════════

def plot_american_mean_error(model, pde, n_t=50, n_samples=1000,
                             save_path=None,
                             title="American Option — Mean Error vs Time (Fig. 3)"):
    """
    Figure 3: Mean absolute error and mean percent error over time.

    For each time t, sample n_samples spatial points, compute the
    DGM prediction vs payoff, and report mean error.
    """
    model.eval()
    device = next(model.parameters()).device
    d = pde.spatial_dim

    t_vals = np.linspace(0.0, pde.T * 0.99, n_t)
    mean_abs_errors = []
    mean_pct_errors = []

    with torch.no_grad():
        for t_val in t_vals:
            t_batch = torch.full((n_samples, 1), t_val, device=device)
            x_lo, x_hi = pde.domain_bounds()
            x_batch = x_lo.to(device) + (x_hi.to(device) - x_lo.to(device)) * torch.rand(
                n_samples, d, device=device
            )
            tx = torch.cat([t_batch, x_batch], dim=1)

            v_dgm = model(tx)
            payoff = pde.payoff(x_batch)

            # Error where payoff > 0 (exercise region)
            mask = (payoff > 0.01).squeeze()
            if mask.sum() > 0:
                abs_err = torch.abs(v_dgm[mask] - payoff[mask])
                pct_err = abs_err / (payoff[mask] + 1e-8) * 100.0
                mean_abs_errors.append(abs_err.mean().item())
                mean_pct_errors.append(pct_err.mean().item())
            else:
                mean_abs_errors.append(0.0)
                mean_pct_errors.append(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(t_vals, mean_abs_errors, 'b-', linewidth=2)
    ax1.set_xlabel('t')
    ax1.set_ylabel('Mean Absolute Error')
    ax1.set_title('Mean Absolute Error')
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_vals, mean_pct_errors, 'r-', linewidth=2)
    ax2.set_xlabel('t')
    ax2.set_ylabel('Mean Percent Error (%)')
    ax2.set_title('Mean Percent Error')
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 4 — Burgers Solution Surface + Time Slices
# ══════════════════════════════════════════════════════════════

def plot_burgers_solution(model, pde, n_t=100, n_x=200,
                          save_path=None,
                          title="Burgers' Equation — Solution (Fig. 4)"):
    """
    Figure 4: Burgers' equation solution as:
      - Left: 3D surface u(t, x)
      - Right: DGM solution at t = 0.25, 0.5, 0.75 time slices

    Captures the formation and propagation of the shock/steep gradient.
    """
    model.eval()
    x_lo, x_hi = pde.domain_bounds()
    x_lo_v, x_hi_v = x_lo.item(), x_hi.item()
    device = next(model.parameters()).device

    t_grid = np.linspace(0, pde.T, n_t)
    x_grid = np.linspace(x_lo_v, x_hi_v, n_x)
    T_mesh, X_mesh = np.meshgrid(t_grid, x_grid)

    t_flat = torch.tensor(T_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    x_flat = torch.tensor(X_mesh.flatten(), dtype=torch.float32, device=device).unsqueeze(1)
    tx = torch.cat([t_flat, x_flat], dim=1)

    with torch.no_grad():
        f_pred = model(tx).cpu().numpy().reshape(n_x, n_t)

    fig = plt.figure(figsize=(14, 5))

    # Left: 3D surface
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(T_mesh, X_mesh, f_pred, cmap='coolwarm',
                     alpha=0.85, rstride=2, cstride=2)
    ax1.set_xlabel('t')
    ax1.set_ylabel('x')
    ax1.set_zlabel('u(t,x)')
    ax1.set_title('DGM Solution Surface')
    ax1.view_init(elev=25, azim=-60)

    # Right: time slice comparisons
    ax2 = fig.add_subplot(122)
    time_slices = [0.0, 0.25, 0.5, 0.75]
    colors = ['k', 'b', 'r', 'g']

    for t_val, color in zip(time_slices, colors):
        x_tensor = torch.tensor(x_grid, dtype=torch.float32, device=device).unsqueeze(1)
        t_tensor = torch.full((n_x, 1), t_val, device=device)
        tx_slice = torch.cat([t_tensor, x_tensor], dim=1)

        with torch.no_grad():
            u_slice = model(tx_slice).cpu().numpy().flatten()

        ax2.plot(x_grid, u_slice, color=color, linewidth=2,
                 label=f't = {t_val:.2f}')

    ax2.set_xlabel('x')
    ax2.set_ylabel('u(t, x)')
    ax2.set_title('Solution at Time Slices')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 5 — Burgers General Solution (Parameterized)
# ══════════════════════════════════════════════════════════════

def plot_burgers_general_solution(models_and_nus: List[Tuple],
                                  pde_class,
                                  t_plot: float = 0.5,
                                  n_x: int = 200,
                                  save_path=None,
                                  title="Burgers — General Solution for Different ν (Fig. 5)"):
    """
    Figure 5: DGM solutions for different viscosity parameters.

    Shows how the neural network captures different solution behaviors
    as the viscosity ν varies (sharp shocks for small ν, diffuse for large ν).

    Args:
        models_and_nus: List of (model, nu_value) tuples, each a
                        separately trained DGM network for that ν.
        pde_class: BurgersEquation class (to get domain bounds).
        t_plot: Time at which to compare solutions.
        n_x: Number of spatial points.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['b', 'r', 'g', 'm', 'c', 'orange']

    for idx, (model, nu_val) in enumerate(models_and_nus):
        model.eval()
        pde = pde_class(nu=nu_val)
        x_lo, x_hi = pde.domain_bounds()
        x_lo_v, x_hi_v = x_lo.item(), x_hi.item()
        device = next(model.parameters()).device

        x_grid = np.linspace(x_lo_v, x_hi_v, n_x)
        x_tensor = torch.tensor(x_grid, dtype=torch.float32, device=device).unsqueeze(1)
        t_tensor = torch.full((n_x, 1), t_plot, device=device)
        tx = torch.cat([t_tensor, x_tensor], dim=1)

        with torch.no_grad():
            u_pred = model(tx).cpu().numpy().flatten()

        color = colors[idx % len(colors)]
        ax.plot(x_grid, u_pred, color=color, linewidth=2,
                label=f'ν = {nu_val:.4f}')

    ax.set_xlabel('x')
    ax.set_ylabel(f'u(t={t_plot:.2f}, x)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 6 — HJB Convergence + Solution
# ══════════════════════════════════════════════════════════════

def plot_hjb_convergence(loss_history, model, pde,
                         n_eval=500,
                         save_path=None,
                         title="HJB Equation (21-D) — Convergence (Fig. 6)"):
    """
    Figure 6: HJB convergence plot.
      - Left: Training loss curve (log scale)
      - Right: DGM vs MC-exact at random evaluation points

    Demonstrates that the DGM network converges to the
    analytical solution in 21 dimensions.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: loss convergence
    iters = [d['iteration'] for d in loss_history]
    total = [d['total'] for d in loss_history]
    interior = [d['interior'] for d in loss_history]

    ax1.semilogy(iters, total, 'k-', linewidth=2, label='Total')
    ax1.semilogy(iters, interior, 'b--', linewidth=1.5, label='Interior')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss (log)')
    ax1.set_title('Training Convergence')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: DGM vs exact at evaluation points
    model.eval()
    device = next(model.parameters()).device
    d = pde.spatial_dim

    with torch.no_grad():
        # Sample evaluation points
        t_eval = torch.rand(n_eval, 1, device=device) * pde.T
        x_lo, x_hi = pde.domain_bounds()
        x_eval = x_lo.to(device) + (x_hi.to(device) - x_lo.to(device)) * torch.rand(
            n_eval, d, device=device
        )
        tx = torch.cat([t_eval, x_eval], dim=1)
        u_dgm = model(tx).cpu().numpy().flatten()
        u_exact = pde.exact_solution(t_eval, x_eval, n_mc=5000).cpu().numpy().flatten()

    ax2.scatter(u_exact, u_dgm, s=5, alpha=0.5, c='blue')
    # Perfect prediction line
    lims = [min(u_exact.min(), u_dgm.min()), max(u_exact.max(), u_dgm.max())]
    ax2.plot(lims, lims, 'r--', linewidth=2, label='Perfect')
    ax2.set_xlabel('Exact Solution (MC)')
    ax2.set_ylabel('DGM Prediction')
    ax2.set_title(f'DGM vs Exact ({d}-D)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# FIGURE 7 — HJB Error Analysis
# ══════════════════════════════════════════════════════════════

def plot_hjb_error(model, pde, n_t=20, n_samples=200,
                   save_path=None,
                   title="HJB Equation (21-D) — Error Analysis (Fig. 7)"):
    """
    Figure 7: HJB error analysis.
      - Left: Mean relative error vs time
      - Right: Histogram of relative errors at a fixed time

    Shows error distribution across the high-dimensional domain.
    """
    model.eval()
    device = next(model.parameters()).device
    d = pde.spatial_dim

    t_vals = np.linspace(0.01, pde.T * 0.99, n_t)
    mean_rel_errors = []
    all_rel_errors_mid = []

    with torch.no_grad():
        x_lo, x_hi = pde.domain_bounds()
        for t_idx, t_val in enumerate(t_vals):
            t_batch = torch.full((n_samples, 1), t_val, device=device)
            x_batch = x_lo.to(device) + (x_hi.to(device) - x_lo.to(device)) * torch.rand(
                n_samples, d, device=device
            )
            tx = torch.cat([t_batch, x_batch], dim=1)
            u_dgm = model(tx).cpu().numpy().flatten()
            u_exact = pde.exact_solution(t_batch, x_batch, n_mc=3000).cpu().numpy().flatten()

            rel_err = np.abs(u_dgm - u_exact) / (np.abs(u_exact) + 1e-8)
            mean_rel_errors.append(np.mean(rel_err))

            # Save errors at midpoint for histogram
            if abs(t_val - pde.T / 2) < (t_vals[1] - t_vals[0]):
                all_rel_errors_mid = rel_err

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: mean relative error vs time
    ax1.plot(t_vals, mean_rel_errors, 'b-o', linewidth=2, markersize=4)
    ax1.set_xlabel('t')
    ax1.set_ylabel('Mean Relative Error')
    ax1.set_title('Mean Relative Error vs Time')
    ax1.grid(True, alpha=0.3)

    # Right: histogram at mid-time
    if len(all_rel_errors_mid) > 0:
        ax2.hist(all_rel_errors_mid, bins=30, color='steelblue',
                 edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Relative Error')
        ax2.set_ylabel('Count')
        ax2.set_title(f'Error Distribution at t = {pde.T/2:.2f}')
        ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# TABLE 1 — American Option Multi-Dimensional Results
# ══════════════════════════════════════════════════════════════

def generate_american_table(results: Dict[int, Dict],
                            save_path=None,
                            title="American Option — Results Across Dimensions (Table 1)"):
    """
    Table 1: Error statistics for American option at different
    dimensionalities (d = 20, 50, 100, 200).

    Args:
        results: Dict mapping dimension d → {
            'final_loss': float,
            'mean_abs_error': float,
            'mean_pct_error': float,
            'max_abs_error': float,
            'training_time': float (seconds),
        }
    """
    dims = sorted(results.keys())

    # Print table to console
    header = f"{'Dim':>5} | {'Final Loss':>12} | {'Mean |Error|':>12} | {'Mean %Error':>12} | {'Max |Error|':>12} | {'Time (s)':>10}"
    sep = "-" * len(header)
    print(f"\n{title}")
    print(sep)
    print(header)
    print(sep)
    for d in dims:
        r = results[d]
        print(f"{d:>5} | {r['final_loss']:>12.4e} | {r['mean_abs_error']:>12.4e} | "
              f"{r['mean_pct_error']:>12.2f}% | {r['max_abs_error']:>12.4e} | "
              f"{r['training_time']:>10.1f}")
    print(sep)

    # Also create a matplotlib table figure
    fig, ax = plt.subplots(figsize=(12, 2 + len(dims) * 0.5))
    ax.axis('off')

    col_labels = ['Dimension', 'Final Loss', 'Mean |Error|', 'Mean %Error', 'Max |Error|', 'Time (s)']
    cell_text = []
    for d in dims:
        r = results[d]
        cell_text.append([
            str(d),
            f"{r['final_loss']:.4e}",
            f"{r['mean_abs_error']:.4e}",
            f"{r['mean_pct_error']:.2f}%",
            f"{r['max_abs_error']:.4e}",
            f"{r['training_time']:.1f}",
        ])

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)

    ax.set_title(title, fontsize=14, pad=20)

    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()

    # Save as JSON too
    if save_path:
        json_path = save_path.replace('.png', '.json')
        with open(json_path, 'w') as f:
            json.dump({str(k): v for k, v in results.items()}, f, indent=2)
        print(f"[Data] Saved: {json_path}")


# ══════════════════════════════════════════════════════════════
# TABLE 2 — Error Summary Across PDEs
# ══════════════════════════════════════════════════════════════

def generate_error_summary_table(results: Dict[str, Dict],
                                 save_path=None,
                                 title="Error Summary Across PDEs (Table 2)"):
    """
    Table 2: Summary of DGM errors across all tested PDEs.

    Args:
        results: Dict mapping pde_name → {
            'dim': int,
            'n_iterations': int,
            'final_loss': float,
            'rel_l2_error': float or None,
            'training_time': float,
        }
    """
    pde_names = list(results.keys())

    header = f"{'PDE':>18} | {'Dim':>5} | {'Iterations':>10} | {'Final Loss':>12} | {'Rel. L2 Error':>14} | {'Time (s)':>10}"
    sep = "-" * len(header)
    print(f"\n{title}")
    print(sep)
    print(header)
    print(sep)
    for name in pde_names:
        r = results[name]
        err_str = f"{r['rel_l2_error']:.4e}" if r.get('rel_l2_error') is not None else "N/A"
        print(f"{name:>18} | {r['dim']:>5} | {r['n_iterations']:>10} | "
              f"{r['final_loss']:>12.4e} | {err_str:>14} | {r['training_time']:>10.1f}")
    print(sep)

    # Matplotlib table
    fig, ax = plt.subplots(figsize=(14, 2 + len(pde_names) * 0.5))
    ax.axis('off')

    col_labels = ['PDE', 'Dim', 'Iterations', 'Final Loss', 'Rel. L2 Error', 'Time (s)']
    cell_text = []
    for name in pde_names:
        r = results[name]
        err_str = f"{r['rel_l2_error']:.4e}" if r.get('rel_l2_error') is not None else "N/A"
        cell_text.append([
            name,
            str(r['dim']),
            str(r['n_iterations']),
            f"{r['final_loss']:.4e}",
            err_str,
            f"{r['training_time']:.1f}",
        ])

    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)

    ax.set_title(title, fontsize=14, pad=20)

    if save_path:
        _ensure_dir(save_path)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved: {save_path}")
    plt.close()

    if save_path:
        json_path = save_path.replace('.png', '.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[Data] Saved: {json_path}")
