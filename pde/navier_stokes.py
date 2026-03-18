"""
2D Incompressible Navier-Stokes Equations for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PDE FORMULATION — 2D Incompressible Navier-Stokes
═══════════════════════════════════════════════════════════════════

Momentum (x-component):
    ∂u/∂t + u·∂u/∂x + v·∂u/∂y = −∂p/∂x + ν(∂²u/∂x² + ∂²u/∂y²)

Momentum (y-component):
    ∂v/∂t + u·∂v/∂x + v·∂v/∂y = −∂p/∂y + ν(∂²v/∂x² + ∂²v/∂y²)

Continuity (incompressibility):
    ∂u/∂x + ∂v/∂y = 0

Three DGM networks for u, v, p.
Validation: Kovasznay flow.
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad
from typing import Tuple, Optional


class NavierStokesEquation(BasePDE):
    """
    2D incompressible Navier-Stokes equations.

    Uses three DGM networks for (u, v, p).
    Input: (t, x, y) → input_dim = 3.

    Kovasznay flow at Re = 1/ν for validation.

    Args:
        nu:   Kinematic viscosity. Default: 0.025 (Re = 40)
        T:    Final time. Default: 1.0
        x_lo, x_hi: x-domain bounds. Default: [-0.5, 1.0]
        y_lo, y_hi: y-domain bounds. Default: [-0.5, 1.5]
    """

    def __init__(self, nu: float = 0.025, T: float = 1.0,
                 x_lo: float = -0.5, x_hi: float = 1.0,
                 y_lo: float = -0.5, y_hi: float = 1.5):
        super().__init__(spatial_dim=2, T=T)
        self.nu = nu
        self.x_lo_val = x_lo
        self.x_hi_val = x_hi
        self.y_lo_val = y_lo
        self.y_hi_val = y_hi

        self.Re = 1.0 / nu
        self.lam = self.Re / 2.0 - math.sqrt(
            (self.Re / 2.0) ** 2 + 4.0 * math.pi ** 2
        )

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        NOT USED for Navier-Stokes (we have 3 separate residuals).
        See compute_residuals().
        """
        raise NotImplementedError(
            "Use compute_residuals(u_net, v_net, p_net, t, x) instead."
        )

    def compute_residuals(
            self, u_pred: torch.Tensor, v_pred: torch.Tensor,
            p_pred: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute all three NS residuals using leaf tensors t and x.

        Args:
            u_pred: x-velocity prediction, shape (N, 1).
            v_pred: y-velocity prediction, shape (N, 1).
            p_pred: pressure prediction, shape (N, 1).
            t:      time, shape (N, 1). requires_grad=True (leaf).
            x:      spatial coords (x, y), shape (N, 2). requires_grad=True (leaf).

        Returns:
            R_u, R_v, R_div: each shape (N, 1)
        """
        # ── Derivatives of u w.r.t. leaf tensors ──
        u_t = grad(u_pred, t)       # ∂u/∂t
        du_dx = grad(u_pred, x)     # (∂u/∂x, ∂u/∂y), shape (N, 2)
        u_x = du_dx[:, 0:1]
        u_y = du_dx[:, 1:2]

        # Second derivatives of u
        du_x_dx = grad(u_x, x)
        u_xx = du_x_dx[:, 0:1]

        du_y_dx = grad(u_y, x)
        u_yy = du_y_dx[:, 1:2]

        # ── Derivatives of v w.r.t. leaf tensors ──
        v_t = grad(v_pred, t)
        dv_dx = grad(v_pred, x)
        v_x = dv_dx[:, 0:1]
        v_y = dv_dx[:, 1:2]

        dv_x_dx = grad(v_x, x)
        v_xx = dv_x_dx[:, 0:1]

        dv_y_dx = grad(v_y, x)
        v_yy = dv_y_dx[:, 1:2]

        # ── Derivatives of p w.r.t. leaf tensor x ──
        dp_dx = grad(p_pred, x)
        p_x = dp_dx[:, 0:1]
        p_y = dp_dx[:, 1:2]

        # ── Residuals ──
        R_u = u_t + u_pred * u_x + v_pred * u_y + p_x - self.nu * (u_xx + u_yy)
        R_v = v_t + u_pred * v_x + v_pred * v_y + p_y - self.nu * (v_xx + v_yy)
        R_div = u_x + v_y

        return R_u, R_v, R_div

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """Kovasznay flow Dirichlet BC. Returns (u, v, p) stacked."""
        xc = x[:, 0:1]
        yc = x[:, 1:2]
        u_bc, v_bc, p_bc = self._kovasznay_solution(xc, yc)
        return torch.cat([u_bc, v_bc, p_bc], dim=1)

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """Kovasznay flow IC at t=0."""
        xc = x[:, 0:1]
        yc = x[:, 1:2]
        u_ic, v_ic, p_ic = self._kovasznay_solution(xc, yc)
        return torch.cat([u_ic, v_ic, p_ic], dim=1)

    def _kovasznay_solution(self, xc, yc):
        exp_lam_x = torch.exp(self.lam * xc)
        u = 1.0 - exp_lam_x * torch.cos(2.0 * math.pi * yc)
        v = (self.lam / (2.0 * math.pi)) * exp_lam_x * torch.sin(2.0 * math.pi * yc)
        p = 0.5 * (1.0 - torch.exp(2.0 * self.lam * xc))
        return u, v, p

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([self.x_lo_val, self.y_lo_val]),
            torch.tensor([self.x_hi_val, self.y_hi_val])
        )

    def exact_solution(self, t: torch.Tensor,
                       x: torch.Tensor) -> torch.Tensor:
        xc = x[:, 0:1]
        yc = x[:, 1:2]
        u, v, p = self._kovasznay_solution(xc, yc)
        return torch.cat([u, v, p], dim=1)

    def has_exact_solution(self) -> bool:
        return True
