"""
American Option Pricing with Free Boundary for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 4.1
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

Multi-dimensional Black-Scholes PDE with early exercise (American put):

    ∂V/∂t + ½ Σᵢ σ² Sᵢ² ∂²V/∂Sᵢ² + r Σᵢ Sᵢ ∂V/∂Sᵢ − r V ≤ 0

with free-boundary constraint V(t, S) ≥ payoff(S).

Terminal: V(T, S) = payoff(S) = max(K − (1/d) Σᵢ Sᵢ, 0)

Penalty approach: penalty = mean( max(payoff − V, 0)² )
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad, hessian_diag
from typing import Tuple, Optional


class AmericanOption(BasePDE):
    """
    Multi-dimensional American put option with free boundary.

    PDE:  ∂V/∂t + ½ Σᵢ σ² Sᵢ² V_{SᵢSᵢ} + r Σᵢ Sᵢ V_{Sᵢ} − rV = 0
    Constraint: V(t,S) ≥ payoff(S)
    Terminal: V(T,S) = max(K − (1/d)ΣSᵢ, 0)
    Penalty: mean(max(payoff − V, 0)²)

    Args:
        spatial_dim:    Number of assets d. Default: 10 (up to 200).
        r:              Risk-free rate. Default: 0.05
        sigma:          Volatility (same for all assets). Default: 0.25
        K:              Strike price. Default: 40.0
        T:              Maturity. Default: 1.0
        S_lo:           Lower bound per asset. Default: 10.0
        S_hi:           Upper bound per asset. Default: 80.0
        penalty_weight: Weight for the free-boundary penalty. Default: 100.0
    """

    def __init__(self, spatial_dim: int = 10, r: float = 0.05,
                 sigma: float = 0.25, K: float = 40.0, T: float = 1.0,
                 S_lo: float = 10.0, S_hi: float = 80.0,
                 penalty_weight: float = 100.0):
        super().__init__(spatial_dim=spatial_dim, T=T)
        self.r = r
        self.sigma = sigma
        self.K = K
        self.S_lo_val = S_lo
        self.S_hi_val = S_hi
        self.penalty_weight = penalty_weight

    def payoff(self, x: torch.Tensor) -> torch.Tensor:
        """payoff(S) = max(K − (1/d) Σᵢ Sᵢ, 0)"""
        avg_S = torch.mean(x, dim=1, keepdim=True)
        return torch.clamp(self.K - avg_S, min=0.0)

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        BS PDE residual for multi-asset. Derivatives taken w.r.t.
        leaf tensors t and x.

        Math:
            residual = V_t + 0.5·σ²·Σᵢ Sᵢ²·V_{SᵢSᵢ}
                           + r·Σᵢ Sᵢ·V_{Sᵢ} − r·V
        """
        S = x  # Asset prices, shape (N, d)

        # ∂V/∂t — w.r.t. leaf tensor t
        V_t = grad(f, t)

        # ∂V/∂Sᵢ for all i — w.r.t. leaf tensor x
        V_S = grad(f, x)                        # (N, d)

        # ∂²V/∂Sᵢ² for each i — w.r.t. leaf tensor x
        V_SS_diag = hessian_diag(f, x)          # (N, d)

        # Diffusion: ½ σ² Σᵢ Sᵢ² V_{SᵢSᵢ}
        diffusion = 0.5 * self.sigma ** 2 * torch.sum(
            S ** 2 * V_SS_diag, dim=1, keepdim=True
        )

        # Drift: r Σᵢ Sᵢ V_{Sᵢ}
        drift = self.r * torch.sum(S * V_S, dim=1, keepdim=True)

        # Discount: −rV
        discount = -self.r * f

        residual = V_t + diffusion + drift + discount
        return residual

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """Boundary: use payoff as proxy."""
        return self.payoff(x)

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """Terminal: V(T, S) = payoff(S)"""
        return self.payoff(x)

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.full((self.spatial_dim,), self.S_lo_val),
            torch.full((self.spatial_dim,), self.S_hi_val)
        )

    def uses_terminal_condition(self) -> bool:
        return True

    def free_boundary_penalty(self, f: torch.Tensor, t: torch.Tensor,
                              x: torch.Tensor) -> torch.Tensor:
        """
        penalty = penalty_weight · mean( max(payoff − V, 0)² )
        """
        p = self.payoff(x)
        violation = torch.clamp(p - f, min=0.0)
        penalty = self.penalty_weight * torch.mean(violation ** 2)
        return penalty

    def has_exact_solution(self) -> bool:
        return False
