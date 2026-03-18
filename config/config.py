"""
Configuration for DGM experiments.

All hyperparameters and domain specifications are gathered here as
dataclasses. Defaults match the paper (arXiv:1708.07469v5, Section 3).

Reference — Section 3:
"We use L = 3 DGM layers with M = 50 neurons per layer.
 Adam optimizer with a piecewise learning rate schedule:
 start at 1e-4, increase to 5e-4, then decay to 1e-7."
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import math


# ============================================================
# Base configuration
# ============================================================

@dataclass
class DGMConfig:
    """
    Base configuration for all DGM experiments.

    Attributes:
        n_layers:      Number of DGM gated layers (L in paper). Default: 3
        hidden_dim:    Width of each hidden layer (M in paper). Default: 50
        activation:    Activation function. Must be 'tanh' per paper.
        n_interior:    # Monte Carlo interior samples per iteration.
        n_boundary:    # Monte Carlo boundary samples per iteration.
        n_initial:     # Monte Carlo initial-condition samples per iteration.
        n_iterations:  Total training iterations.
        lr_schedule:   List of (iteration, learning_rate) breakpoints.
                       Piecewise-constant schedule from Section 3.
        save_interval: Save checkpoint every N iterations.
        log_interval:  Print loss every N iterations.
        seed:          Random seed for reproducibility.
        use_compile:   Enable torch.compile() for RTX 3050 acceleration.
        use_amp:       Enable mixed-precision (torch.cuda.amp).
    """
    # Architecture (Section 2.2)
    n_layers: int = 3
    hidden_dim: int = 50
    activation: str = "tanh"

    # Sampling (Section 2.3)
    n_interior: int = 1000
    n_boundary: int = 200
    n_initial: int = 200

    # Training (Section 3)
    n_iterations: int = 50000
    lr_schedule: List[Tuple[int, float]] = field(default_factory=lambda: [
        (0, 1e-4),
        (5000, 5e-4),
        (10000, 1e-4),
        (20000, 5e-5),
        (30000, 1e-5),
        (40000, 5e-6),
        (45000, 1e-6),
        (48000, 5e-7),
        (49000, 1e-7),
    ])

    # Logging / checkpointing
    save_interval: int = 5000
    log_interval: int = 100
    seed: int = 42

    # RTX 3050 acceleration
    use_compile: bool = False   # Set True if torch.compile works on your setup
    use_amp: bool = True


# ============================================================
# Per-PDE configurations
# ============================================================

@dataclass
class HeatConfig(DGMConfig):
    """
    Heat equation:  u_t = ν · u_xx   on [0,T] × [0,1]
    IC: u(0,x) = sin(πx),  BC: u(t,0) = u(t,1) = 0
    Exact: u(t,x) = exp(−ν π² t) sin(πx)
    """
    pde_name: str = "heat"
    nu: float = 1.0             # Diffusivity coefficient
    T: float = 1.0              # Final time
    x_lo: float = 0.0           # Spatial domain lower bound
    x_hi: float = 1.0           # Spatial domain upper bound
    spatial_dim: int = 1        # 1-D problem
    n_iterations: int = 50000


@dataclass
class BurgersConfig(DGMConfig):
    """
    Burgers' equation (Section 4.2):
        u_t + u · u_x − ν · u_xx = 0   on [0,T] × [x_lo, x_hi]

    Parameterized viscosity ν. IC/BC depend on specific test case.
    """
    pde_name: str = "burgers"
    nu: float = 0.01            # Viscosity / (π) — small = sharp front
    T: float = 1.0
    x_lo: float = -1.0
    x_hi: float = 1.0
    spatial_dim: int = 1
    n_iterations: int = 50000


@dataclass
class BlackScholesConfig(DGMConfig):
    """
    Black-Scholes European call option:
        ∂V/∂t + ½ σ² S² ∂²V/∂S² + r S ∂V/∂S − r V = 0

    Terminal condition (backward in time):  V(T, S) = max(S − K, 0)
    Boundary:  V(t, 0) = 0,  V(t, S_max) ≈ S_max − K exp(−r(T−t))
    """
    pde_name: str = "black_scholes"
    r: float = 0.05             # Risk-free rate
    sigma: float = 0.25         # Volatility
    K: float = 50.0             # Strike price
    T: float = 1.0              # Maturity
    S_lo: float = 0.0           # Asset price lower bound
    S_hi: float = 200.0         # Asset price upper bound (≈ 4K)
    spatial_dim: int = 1
    n_iterations: int = 50000


@dataclass
class HJBConfig(DGMConfig):
    """
    Hamilton-Jacobi-Bellman equation (Section 4.3):
        ∂u/∂t + Δu − λ · ‖∇u‖² = 0   on [0,T] × ℝ^d

    Terminal condition:  u(T, x) = g(x) = ln((1 + ‖x‖²) / 2)
    Dimension d = 21 as in the paper.
    """
    pde_name: str = "hjb"
    spatial_dim: int = 21       # 21-dimensional as in paper
    lam: float = 1.0            # λ coefficient
    T: float = 1.0
    x_lo: float = -1.0          # Domain per dimension
    x_hi: float = 1.0
    n_iterations: int = 50000
    n_interior: int = 5000
    n_initial: int = 5000


@dataclass
class AmericanOptionConfig(DGMConfig):
    """
    American put option with free boundary (Section 4.1):
        Multi-dimensional Black-Scholes PDE with early exercise constraint.

    Penalty approach:
        penalty = E[ max(payoff(x) − V(t,x), 0)^2 ]

    Payoff:  max(K − (1/d)·ΣSᵢ, 0)  (arithmetic average put)
    """
    pde_name: str = "american_option"
    spatial_dim: int = 10       # Scalable up to 200
    r: float = 0.05             # Risk-free rate
    sigma: float = 0.25         # Volatility (same for each asset)
    K: float = 40.0             # Strike price
    T: float = 1.0              # Maturity
    S_lo: float = 10.0          # Lower bound per asset
    S_hi: float = 80.0          # Upper bound per asset
    penalty_weight: float = 100.0   # Weight for free-boundary penalty
    n_iterations: int = 100000  # More iterations for high-dim
    n_interior: int = 5000
    n_initial: int = 5000


@dataclass
class NavierStokesConfig(DGMConfig):
    """
    2D incompressible Navier-Stokes:
        u_t + (u·∇)u = −∇p + ν Δu
        ∇·u = 0

    Kovasznay flow for validation at low Reynolds number.
    Domain: [0,T] × [−0.5, 1.0] × [−0.5, 1.5] (standard Kovasznay)
    """
    pde_name: str = "navier_stokes"
    spatial_dim: int = 2
    nu: float = 0.025           # Kinematic viscosity (Re = 1/ν = 40)
    T: float = 1.0
    x_lo: float = -0.5
    x_hi: float = 1.0
    y_lo: float = -0.5
    y_hi: float = 1.5
    n_iterations: int = 50000
    n_interior: int = 5000
    n_boundary: int = 2000
    n_initial: int = 2000


# ============================================================
# Factory
# ============================================================

PDE_CONFIGS: Dict[str, type] = {
    "heat": HeatConfig,
    "burgers": BurgersConfig,
    "black_scholes": BlackScholesConfig,
    "hjb": HJBConfig,
    "american_option": AmericanOptionConfig,
    "navier_stokes": NavierStokesConfig,
}


def get_config(pde_name: str, **overrides) -> DGMConfig:
    """
    Retrieve a default config for the given PDE, with optional overrides.

    Usage:
        cfg = get_config("heat", n_iterations=10000, nu=0.5)
    """
    if pde_name not in PDE_CONFIGS:
        raise ValueError(
            f"Unknown PDE '{pde_name}'. Choose from: {list(PDE_CONFIGS.keys())}"
        )
    return PDE_CONFIGS[pde_name](**overrides)
