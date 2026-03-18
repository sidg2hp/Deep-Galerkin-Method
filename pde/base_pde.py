"""
Base PDE class for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 2.1
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

The DGM solves PDEs of the general form:

    ∂u/∂t + ℒu = 0           on [0, T] × Ω        (interior)
    u(t, x) = g(t, x)        on [0, T] × ∂Ω       (boundary)
    u(0, x) = u₀(x)          on Ω                   (initial)

    or, for terminal-condition problems:
    u(T, x) = u_T(x)         on Ω                   (terminal)

where ℒ is a differential operator (potentially nonlinear).

Each PDE subclass must define:
  - The differential operator residual for interior loss
  - Boundary conditions
  - Initial (or terminal) conditions
  - Domain bounds for sampling

The loss function (Section 2.3) is:
    J(θ) = E_ν₁[(∂f/∂t + ℒf)²]
         + E_ν₂[(f − g)²]
         + E_ν₃[(f(0,x) − u₀(x))²]
"""

import torch
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class BasePDE(ABC):
    """
    Abstract base class for PDE problems solved via DGM.

    Every PDE must implement:
      - differential_operator_residual: the PDE residual for interior loss
      - boundary_condition: target values on ∂Ω
      - initial_condition: target values at t=0 (or t=T for backward PDEs)
      - domain_bounds: spatial domain specification

    Optional:
      - exact_solution: analytical solution for validation
    """

    def __init__(self, spatial_dim: int, T: float):
        """
        Args:
            spatial_dim: Number of spatial dimensions d.
            T: Final time.
        """
        self.spatial_dim = spatial_dim
        self.T = T

    @property
    def input_dim(self) -> int:
        """Input dimension for the DGM network: d + 1 (time + space)."""
        return self.spatial_dim + 1

    @abstractmethod
    def differential_operator_residual(
            self, f: torch.Tensor, t: torch.Tensor,
            x: torch.Tensor) -> torch.Tensor:
        """
        Compute the PDE residual: (∂f/∂t + ℒf) evaluated at (t, x).

        This is the quantity that should be zero for a true solution.
        The interior loss is E[(residual)²].

        Args:
            f: Network output f(t, x; θ), shape (N, 1).
               Must come from a forward pass with create_graph=True.
            t: Time coordinate, shape (N, 1). requires_grad=True.
            x: Spatial coordinates, shape (N, d). requires_grad=True.

        Returns:
            residual: shape (N, 1). The PDE residual at each sample.
        """
        pass

    @abstractmethod
    def boundary_condition(self, t: torch.Tensor,
                           x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the boundary condition g(t, x) on ∂Ω.

        Args:
            t: shape (N, 1)
            x: shape (N, d), points on the boundary ∂Ω

        Returns:
            g: shape (N, 1), target values
        """
        pass

    @abstractmethod
    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the initial condition u₀(x) at t = 0.

        For terminal-value problems (e.g., Black-Scholes), this returns
        u_T(x), the terminal condition at t = T. The naming convention
        "initial" is used for consistency with the loss formulation.

        Args:
            x: shape (N, d), spatial points in Ω

        Returns:
            u0: shape (N, 1), initial/terminal values
        """
        pass

    @abstractmethod
    def domain_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the spatial domain bounds.

        Returns:
            x_lo: shape (d,), lower bounds per dimension
            x_hi: shape (d,), upper bounds per dimension
        """
        pass

    def exact_solution(self, t: torch.Tensor,
                       x: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Analytical solution for validation (if available).

        Args:
            t: shape (N, 1)
            x: shape (N, d)

        Returns:
            u_exact: shape (N, 1), or None if no exact solution exists.
        """
        return None

    def has_exact_solution(self) -> bool:
        """Whether this PDE has an analytical solution for validation."""
        return False

    def free_boundary_penalty(self, f: torch.Tensor, t: torch.Tensor,
                              x: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Free-boundary penalty term (only for American option).

        Default: None (no penalty).

        Override in AmericanOption to return:
            mean( max(payoff(x) − f(t,x), 0)² )

        Args:
            f: Network output, shape (N, 1).
            t: Time, shape (N, 1).
            x: Space, shape (N, d).

        Returns:
            penalty: scalar tensor, or None.
        """
        return None

    def uses_terminal_condition(self) -> bool:
        """
        Whether this PDE uses a terminal condition (t=T) instead of
        an initial condition (t=0).

        Override and return True for backward-in-time PDEs
        (Black-Scholes, HJB, American option).
        """
        return False
