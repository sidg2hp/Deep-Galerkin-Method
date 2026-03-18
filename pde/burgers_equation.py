"""
Burgers' Equation for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 4.2
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

PDE formulation (viscous Burgers' equation):

    ∂u/∂t + u · ∂u/∂x − ν · ∂²u/∂x² = 0    on [0, T] × [x_lo, x_hi]

Initial condition:
    u(0, x) = −sin(πx)

Boundary conditions:
    u(t, x_lo) = 0
    u(t, x_hi) = 0

The viscosity parameter ν controls the sharpness of the solution.
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad
from typing import Tuple


class BurgersEquation(BasePDE):
    """
    1D viscous Burgers' equation.

    PDE:  ∂u/∂t + u·∂u/∂x − ν·∂²u/∂x² = 0
    IC:   u(0, x) = −sin(πx)
    BC:   u(t, −1) = u(t, 1) = 0

    Args:
        nu:   Viscosity coefficient. Default: 0.01/π
        T:    Final time. Default: 1.0
        x_lo: Left boundary. Default: -1.0
        x_hi: Right boundary. Default: 1.0
    """

    def __init__(self, nu: float = 0.01 / math.pi, T: float = 1.0,
                 x_lo: float = -1.0, x_hi: float = 1.0):
        super().__init__(spatial_dim=1, T=T)
        self.nu = nu
        self.x_lo_val = x_lo
        self.x_hi_val = x_hi

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        PDE residual: ∂f/∂t + f · ∂f/∂x − ν · ∂²f/∂x²

        Derivatives taken w.r.t. leaf tensors t and x.

        Math:
            residual = f_t + f * f_x − ν * f_xx
        """
        # First derivatives w.r.t. leaf tensors
        f_t = grad(f, t)
        f_x = grad(f, x)

        # Second derivative ∂²f/∂x²
        f_xx = grad(f_x, x)

        # Residual: f_t + f * f_x − ν * f_xx = 0
        residual = f_t + f * f_x - self.nu * f_xx
        return residual

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """Dirichlet BC: u(t, x_lo) = u(t, x_hi) = 0"""
        return torch.zeros(t.shape[0], 1, device=t.device)

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """IC: u(0, x) = −sin(πx)"""
        return -torch.sin(math.pi * x)

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Spatial domain [x_lo, x_hi]."""
        return (
            torch.tensor([self.x_lo_val]),
            torch.tensor([self.x_hi_val])
        )

    def has_exact_solution(self) -> bool:
        return False
