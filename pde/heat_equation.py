"""
Heat Equation for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PDE FORMULATION
═══════════════════════════════════════════════════════════════════

    ∂u/∂t = ν · ∂²u/∂x²       on [0, T] × [0, 1]

Or equivalently (residual form):
    ∂u/∂t − ν · ∂²u/∂x² = 0

Initial condition:
    u(0, x) = sin(πx)

Boundary conditions:
    u(t, 0) = 0
    u(t, 1) = 0

Exact solution (for validation):
    u(t, x) = exp(−ν π² t) · sin(πx)

This is a standard parabolic PDE used as a baseline test.
The DGM network approximates u(t, x) and the interior loss
penalizes the residual (u_t − ν u_xx)².
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad
from typing import Tuple


class HeatEquation(BasePDE):
    """
    1D Heat equation with Dirichlet boundary conditions.

    PDE:  ∂u/∂t − ν · ∂²u/∂x² = 0
    IC:   u(0, x) = sin(πx)
    BC:   u(t, 0) = u(t, 1) = 0
    Exact: u(t, x) = exp(−νπ²t) sin(πx)

    Args:
        nu: Thermal diffusivity coefficient. Default: 1.0
        T:  Final time. Default: 1.0
        x_lo: Left boundary. Default: 0.0
        x_hi: Right boundary. Default: 1.0
    """

    def __init__(self, nu: float = 1.0, T: float = 1.0,
                 x_lo: float = 0.0, x_hi: float = 1.0):
        super().__init__(spatial_dim=1, T=T)
        self.nu = nu
        self.x_lo_val = x_lo
        self.x_hi_val = x_hi

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        PDE residual: ∂f/∂t − ν · ∂²f/∂x²

        Derivatives are taken w.r.t. the original leaf tensors t and x
        (which are connected to f through the model's forward pass).

        Math:
            residual = f_t − ν · f_xx
        """
        # ∂f/∂t — differentiate w.r.t. t (leaf tensor)
        f_t = grad(f, t)

        # ∂f/∂x — differentiate w.r.t. x (leaf tensor)
        f_x = grad(f, x)

        # ∂²f/∂x² — differentiate f_x w.r.t. x
        f_xx = grad(f_x, x)

        # Residual: f_t − ν · f_xx = 0
        residual = f_t - self.nu * f_xx
        return residual

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """
        Dirichlet BC: u(t, 0) = u(t, 1) = 0

        Returns zeros for all boundary points.
        """
        return torch.zeros(t.shape[0], 1, device=t.device)

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """
        IC: u(0, x) = sin(πx)
        """
        return torch.sin(math.pi * x)

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Spatial domain [0, 1]."""
        return (
            torch.tensor([self.x_lo_val]),
            torch.tensor([self.x_hi_val])
        )

    def exact_solution(self, t: torch.Tensor,
                       x: torch.Tensor) -> torch.Tensor:
        """
        Exact: u(t, x) = exp(−νπ²t) · sin(πx)
        """
        return torch.exp(-self.nu * math.pi ** 2 * t) * torch.sin(math.pi * x)

    def has_exact_solution(self) -> bool:
        return True
