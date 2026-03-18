"""
Hamilton-Jacobi-Bellman (HJB) Equation for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 4.3
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

High-dimensional HJB equation (21-dimensional example):

    ∂u/∂t + Δu − λ · ‖∇u‖² = 0    on [0, T] × ℝ^d

where:
    Δu   = Laplacian = Σᵢ ∂²u/∂xᵢ²
    ‖∇u‖² = Σᵢ (∂u/∂xᵢ)²

Terminal condition (t = T):
    u(T, x) = g(x) = ln( (1 + ‖x‖²) / 2 )

Exact solution via Hopf-Cole:
    u(t, x) = −(1/λ) · ln( E[ exp(−λ · g(x + √2 · W_{T−t})) ] )
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad, laplacian, gradient_norm_squared
from typing import Tuple


class HJBEquation(BasePDE):
    """
    High-dimensional Hamilton-Jacobi-Bellman equation.

    PDE:      ∂u/∂t + Δu − λ·‖∇u‖² = 0
    Terminal: u(T, x) = ln((1 + ‖x‖²) / 2)
    Domain:   [0, T] × [x_lo, x_hi]^d

    Args:
        spatial_dim: Number of spatial dimensions. Default: 21
        lam:         λ coefficient. Default: 1.0
        T:           Final time. Default: 1.0
        x_lo:        Lower bound per dimension. Default: -1.0
        x_hi:        Upper bound per dimension. Default: 1.0
    """

    def __init__(self, spatial_dim: int = 21, lam: float = 1.0,
                 T: float = 1.0, x_lo: float = -1.0, x_hi: float = 1.0):
        super().__init__(spatial_dim=spatial_dim, T=T)
        self.lam = lam
        self.x_lo_val = x_lo
        self.x_hi_val = x_hi

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        PDE residual: ∂u/∂t + Δu − λ · ‖∇u‖²

        All derivatives taken w.r.t. leaf tensors t and x.

        Math:
            residual = u_t + Σᵢ u_{xᵢxᵢ} − λ · Σᵢ (u_{xᵢ})²
        """
        # ∂f/∂t — w.r.t. leaf tensor t
        f_t = grad(f, t)

        # Laplacian: Δf = Σᵢ ∂²f/∂xᵢ² — w.r.t. leaf tensor x
        lap_f = laplacian(f, x)

        # Gradient norm squared: ‖∇_x f‖² — w.r.t. leaf tensor x
        grad_norm_sq = gradient_norm_squared(f, x)

        # Residual: f_t + Δf − λ · ‖∇f‖²
        residual = f_t + lap_f - self.lam * grad_norm_sq
        return residual

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """
        No explicit boundary conditions for HJB on ℝ^d.
        Use terminal value on boundary as soft constraint.
        """
        return self._terminal_value(x)

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """
        Terminal condition at t = T:
            u(T, x) = g(x) = ln((1 + ‖x‖²) / 2)
        """
        return self._terminal_value(x)

    def _terminal_value(self, x: torch.Tensor) -> torch.Tensor:
        """g(x) = ln( (1 + ‖x‖²) / 2 )"""
        x_norm_sq = torch.sum(x ** 2, dim=1, keepdim=True)
        return torch.log((1.0 + x_norm_sq) / 2.0)

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.full((self.spatial_dim,), self.x_lo_val),
            torch.full((self.spatial_dim,), self.x_hi_val)
        )

    def uses_terminal_condition(self) -> bool:
        return True

    def exact_solution(self, t: torch.Tensor,
                       x: torch.Tensor,
                       n_mc: int = 10000) -> torch.Tensor:
        """
        Monte Carlo approximation of exact solution via Hopf-Cole:
            u(t,x) = −(1/λ) ln( E[exp(−λ g(x + √2 W_{T−t}))] )
        """
        N, d = x.shape
        tau = self.T - t

        with torch.no_grad():
            Z = torch.randn(N, n_mc, d, device=x.device)
            sqrt_2_tau = torch.sqrt(2.0 * tau).unsqueeze(1)
            x_expanded = x.unsqueeze(1)
            endpoints = x_expanded + sqrt_2_tau * Z

            endpoint_norm_sq = torch.sum(endpoints ** 2, dim=2)
            g_vals = torch.log((1.0 + endpoint_norm_sq) / 2.0)

            exp_vals = torch.exp(-self.lam * g_vals)
            expectation = torch.mean(exp_vals, dim=1, keepdim=True)

            u_exact = -(1.0 / self.lam) * torch.log(expectation + 1e-10)

        return u_exact

    def has_exact_solution(self) -> bool:
        return True
