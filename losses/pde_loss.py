"""
PDE Loss Function for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 2.3
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

The loss function has three (optionally four) components:

    J(θ) = E_ν₁[ (∂f/∂t + ℒf)² ]         — interior (PDE residual)
         + E_ν₂[ (f − g)² ]               — boundary
         + E_ν₃[ (f(0,x) − u₀(x))² ]     — initial / terminal
         + penalty(f)                       — free boundary (American only)

where:
    ν₁ = distribution over interior of the domain
    ν₂ = distribution over the boundary
    ν₃ = distribution over initial time (or terminal time)

Each expectation is approximated by the empirical mean over
Monte Carlo samples drawn fresh each iteration.

IMPORTANT AUTOGRAD NOTE:
    The model receives torch.cat([t, x], dim=1) as input.
    To differentiate w.r.t. the original leaf tensors t and x,
    the PDE residual methods accept t and x directly and compute
    derivatives via torch.autograd.grad w.r.t. those leaf tensors.
    The concatenation must happen INSIDE the loss function before
    the model forward pass so that t and x remain graph leaves.
"""

import torch
from typing import Dict, Optional


def compute_pde_loss(
        model: torch.nn.Module,
        pde,
        t_interior: torch.Tensor,
        x_interior: torch.Tensor,
        t_boundary: torch.Tensor,
        x_boundary: torch.Tensor,
        t_initial: torch.Tensor,
        x_initial: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Compute the full DGM loss (Section 2.3).

    The key design: we concatenate [t, x] ourselves and pass
    through the model, but then give the PDE residual function
    access to the original t, x leaf tensors so that
    torch.autograd.grad can differentiate through the graph.

    Args:
        model:      DGM network f(t, x; θ).
        pde:        PDE object (subclass of BasePDE).
        t_interior: (N₁, 1) time coords for interior samples.
        x_interior: (N₁, d) space coords for interior samples.
        t_boundary: (N₂, 1) time coords for boundary samples.
        x_boundary: (N₂, d) space coords for boundary samples.
        t_initial:  (N₃, 1) time coords for initial/terminal samples.
        x_initial:  (N₃, d) space coords for initial/terminal samples.

    Returns:
        Dictionary with keys:
            'total':    Total loss J(θ)
            'interior': E[(PDE residual)²]
            'boundary': E[(f − g)²]
            'initial':  E[(f(0,x) − u₀(x))²]
            'penalty':  Free-boundary penalty (0 if not applicable)
    """
    # ── 1. Interior loss: E[(PDE residual)²] ──
    # Forward pass: concatenate t and x, keeping both as graph leaves
    tx_interior = torch.cat([t_interior, x_interior], dim=1)
    f_interior = model(tx_interior)

    # PDE residual: ∂f/∂t + ℒf (should be zero)
    # The residual function uses torch.autograd.grad w.r.t. t and x
    residual = pde.differential_operator_residual(
        f_interior, t_interior, x_interior
    )
    loss_interior = torch.mean(residual ** 2)

    # ── 2. Boundary loss: E[(f − g)²] ──
    tx_boundary = torch.cat([t_boundary, x_boundary], dim=1)
    f_boundary = model(tx_boundary)

    g_boundary = pde.boundary_condition(t_boundary, x_boundary)
    loss_boundary = torch.mean((f_boundary - g_boundary) ** 2)

    # ── 3. Initial/terminal condition loss: E[(f(t₀,x) − u₀(x))²] ──
    tx_initial = torch.cat([t_initial, x_initial], dim=1)
    f_initial = model(tx_initial)

    u0 = pde.initial_condition(x_initial)
    loss_initial = torch.mean((f_initial - u0) ** 2)

    # ── 4. Free-boundary penalty (American option only) ──
    loss_penalty = torch.tensor(0.0, device=f_interior.device)
    penalty_val = pde.free_boundary_penalty(f_interior, t_interior, x_interior)
    if penalty_val is not None:
        loss_penalty = penalty_val

    # ── Total loss ──
    total_loss = loss_interior + loss_boundary + loss_initial + loss_penalty

    return {
        'total': total_loss,
        'interior': loss_interior,
        'boundary': loss_boundary,
        'initial': loss_initial,
        'penalty': loss_penalty,
    }


def compute_navier_stokes_loss(
        u_net: torch.nn.Module,
        v_net: torch.nn.Module,
        p_net: torch.nn.Module,
        pde,
        t_interior: torch.Tensor,
        x_interior: torch.Tensor,
        t_boundary: torch.Tensor,
        x_boundary: torch.Tensor,
        t_initial: torch.Tensor,
        x_initial: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Compute loss for Navier-Stokes (3 networks: u, v, p).

    Interior loss: mean(R_u²) + mean(R_v²) + mean(R_div²)
    Boundary loss: mean((u−u_bc)²) + mean((v−v_bc)²) + mean((p−p_bc)²)
    Initial loss:  mean((u−u_ic)²) + mean((v−v_ic)²) + mean((p−p_ic)²)
    """
    # ── Interior residuals ──
    txy_int = torch.cat([t_interior, x_interior], dim=1)
    u_pred = u_net(txy_int)
    v_pred = v_net(txy_int)
    p_pred = p_net(txy_int)

    R_u, R_v, R_div = pde.compute_residuals(
        u_pred, v_pred, p_pred, t_interior, x_interior
    )

    loss_interior = (torch.mean(R_u ** 2)
                     + torch.mean(R_v ** 2)
                     + torch.mean(R_div ** 2))

    # ── Boundary conditions (Kovasznay) ──
    txy_bc = torch.cat([t_boundary, x_boundary], dim=1)
    u_bc_pred = u_net(txy_bc)
    v_bc_pred = v_net(txy_bc)
    p_bc_pred = p_net(txy_bc)

    bc_target = pde.boundary_condition(t_boundary, x_boundary)  # (N, 3)
    u_bc_target = bc_target[:, 0:1]
    v_bc_target = bc_target[:, 1:2]
    p_bc_target = bc_target[:, 2:3]

    loss_boundary = (torch.mean((u_bc_pred - u_bc_target) ** 2)
                     + torch.mean((v_bc_pred - v_bc_target) ** 2)
                     + torch.mean((p_bc_pred - p_bc_target) ** 2))

    # ── Initial conditions ──
    txy_ic = torch.cat([t_initial, x_initial], dim=1)
    u_ic_pred = u_net(txy_ic)
    v_ic_pred = v_net(txy_ic)
    p_ic_pred = p_net(txy_ic)

    ic_target = pde.initial_condition(x_initial)  # (N, 3)
    u_ic_target = ic_target[:, 0:1]
    v_ic_target = ic_target[:, 1:2]
    p_ic_target = ic_target[:, 2:3]

    loss_initial = (torch.mean((u_ic_pred - u_ic_target) ** 2)
                    + torch.mean((v_ic_pred - v_ic_target) ** 2)
                    + torch.mean((p_ic_pred - p_ic_target) ** 2))

    total_loss = loss_interior + loss_boundary + loss_initial

    return {
        'total': total_loss,
        'interior': loss_interior,
        'boundary': loss_boundary,
        'initial': loss_initial,
        'penalty': torch.tensor(0.0, device=t_interior.device),
    }
