"""
Black-Scholes Equation (European Call Option) for DGM.

═══════════════════════════════════════════════════════════════════
PDE FORMULATION (standard Black-Scholes, no free boundary)
═══════════════════════════════════════════════════════════════════

    ∂V/∂t + ½ σ² S² ∂²V/∂S² + r S ∂V/∂S − r V = 0

on [0, T] × [0, S_max].

Terminal condition (payoff at maturity):
    V(T, S) = max(S − K, 0)

Boundary conditions:
    V(t, 0) = 0
    V(t, S_max) ≈ S_max − K exp(−r(T−t))

Exact solution (Black-Scholes formula):
    V(t, S) = S·N(d₁) − K·exp(−r(T−t))·N(d₂)
    d₁ = [ln(S/K) + (r + σ²/2)(T−t)] / [σ√(T−t)]
    d₂ = d₁ − σ√(T−t)
"""

import torch
import math
from pde.base_pde import BasePDE
from utils.autodiff import grad
from typing import Tuple


class BlackScholesEquation(BasePDE):
    """
    Black-Scholes PDE for European call option pricing.

    PDE:  ∂V/∂t + ½σ²S²·∂²V/∂S² + rS·∂V/∂S − rV = 0
    Terminal:  V(T, S) = max(S − K, 0)
    BC:   V(t, 0) = 0,  V(t, S_max) = S_max − K·exp(−r(T−t))

    Args:
        r:     Risk-free rate. Default: 0.05
        sigma: Volatility. Default: 0.25
        K:     Strike price. Default: 50.0
        T:     Maturity. Default: 1.0
        S_lo:  Lower bound for S. Default: 0.0
        S_hi:  Upper bound for S. Default: 200.0
    """

    def __init__(self, r: float = 0.05, sigma: float = 0.25,
                 K: float = 50.0, T: float = 1.0,
                 S_lo: float = 0.0, S_hi: float = 200.0):
        super().__init__(spatial_dim=1, T=T)
        self.r = r
        self.sigma = sigma
        self.K = K
        self.S_lo = S_lo
        self.S_hi = S_hi

    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        PDE residual for Black-Scholes:
            ∂V/∂t + ½σ²S²·∂²V/∂S² + rS·∂V/∂S − rV

        Here x represents S (asset price), f represents V.
        Derivatives taken w.r.t. leaf tensors t and x.

        Math:
            residual = V_t + 0.5·σ²·S²·V_SS + r·S·V_S − r·V
        """
        S = x  # Asset price

        # First derivatives w.r.t. leaf tensors
        V_t = grad(f, t)       # ∂V/∂t
        V_S = grad(f, x)       # ∂V/∂S

        # Second derivative ∂²V/∂S²
        V_SS = grad(V_S, x)

        # Black-Scholes residual
        residual = (V_t
                    + 0.5 * self.sigma ** 2 * S ** 2 * V_SS
                    + self.r * S * V_S
                    - self.r * f)
        return residual

    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """
        Boundary conditions:
            V(t, 0) = 0
            V(t, S_max) ≈ S_max − K·exp(−r(T−t))
        """
        S = x[:, 0:1]
        bc = torch.where(
            S < (self.S_lo + self.S_hi) / 2.0,
            torch.zeros_like(S),
            S - self.K * torch.exp(-self.r * (self.T - t))
        )
        return bc

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """
        Terminal condition at t = T:
            V(T, S) = max(S − K, 0)
        """
        S = x
        return torch.clamp(S - self.K, min=0.0)

    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([self.S_lo]),
            torch.tensor([self.S_hi])
        )

    def uses_terminal_condition(self) -> bool:
        return True

    def exact_solution(self, t: torch.Tensor,
                       x: torch.Tensor) -> torch.Tensor:
        """
        Black-Scholes analytical formula for European call.

        V(t, S) = S·N(d₁) − K·exp(−r·τ)·N(d₂)
        """
        S = x
        tau = self.T - t
        tau = torch.clamp(tau, min=1e-8)

        d1 = (torch.log(S / self.K) +
              (self.r + 0.5 * self.sigma ** 2) * tau) / (self.sigma * torch.sqrt(tau))
        d2 = d1 - self.sigma * torch.sqrt(tau)

        N_d1 = 0.5 * (1.0 + torch.erf(d1 / math.sqrt(2.0)))
        N_d2 = 0.5 * (1.0 + torch.erf(d2 / math.sqrt(2.0)))

        V = S * N_d1 - self.K * torch.exp(-self.r * tau) * N_d2
        return V

    def has_exact_solution(self) -> bool:
        return True
