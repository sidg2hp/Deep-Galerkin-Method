"""
Automatic differentiation utilities for the Deep Galerkin Method.

All PDE residuals require derivatives of the neural network output
with respect to its inputs (t, x). This module provides clean helper
functions built on torch.autograd.grad with create_graph=True so that
gradients flow through the computation graph for higher-order
derivatives and backpropagation.

Reference: Section 2.1–2.3 of arXiv:1708.07469v5
"Derivatives of f with respect to t and x are computed using
automatic differentiation."

IMPORTANT: Finite differences or any other approximation = FORBIDDEN.
All derivatives MUST use torch.autograd.grad(..., create_graph=True).
"""

import torch
from typing import Optional


def grad(y: torch.Tensor, x: torch.Tensor,
         create_graph: bool = True,
         retain_graph: bool = True) -> torch.Tensor:
    """
    Compute ∂y/∂x using automatic differentiation.

    Args:
        y: Output tensor, shape (N, 1) or (N,).
        x: Input tensor w.r.t. which differentiation is performed,
           shape (N, d). Must have requires_grad=True.
        create_graph: If True, the graph of the derivative will be
                      constructed, allowing higher-order derivatives.
        retain_graph: If True, retain the computational graph.

    Returns:
        dy_dx: Tensor of shape (N, d) containing ∂y/∂xᵢ for each
               component xᵢ.

    Math:
        dy_dx[j, i] = ∂y[j] / ∂x[j, i]
    """
    # Ensure y is the right shape for grad_outputs
    if y.dim() == 1:
        y = y.unsqueeze(-1)

    grad_outputs = torch.ones_like(y)
    dy_dx = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
        retain_graph=retain_graph,
    )[0]
    return dy_dx


def partial_derivative(y: torch.Tensor, x: torch.Tensor,
                       dim: int,
                       create_graph: bool = True) -> torch.Tensor:
    """
    Compute ∂y/∂x_dim — partial derivative w.r.t. a single component.

    Args:
        y: Output tensor, shape (N, 1).
        x: Input tensor, shape (N, d). Must have requires_grad=True.
        dim: Index of the component to differentiate w.r.t. (0-indexed).

    Returns:
        Tensor of shape (N, 1) containing ∂y/∂x_{dim}.
    """
    dy_dx = grad(y, x, create_graph=create_graph)
    return dy_dx[:, dim:dim + 1]


def laplacian(y: torch.Tensor, x: torch.Tensor,
              create_graph: bool = True) -> torch.Tensor:
    """
    Compute the Laplacian Δy = Σᵢ ∂²y/∂xᵢ².

    This is the trace of the Hessian, computed as the sum of
    second-order diagonal partial derivatives.

    Args:
        y: Output tensor, shape (N, 1).
        x: Input tensor, shape (N, d). Must have requires_grad=True.

    Returns:
        Tensor of shape (N, 1) containing Δy evaluated at each point.

    Math:
        Δy = ∂²y/∂x₁² + ∂²y/∂x₂² + ... + ∂²y/∂x_d²
    """
    d = x.shape[1]
    # First-order gradient: ∂y/∂xᵢ for all i
    dy_dx = grad(y, x, create_graph=True)

    laplacian_val = torch.zeros_like(y)
    for i in range(d):
        # Second-order: ∂²y/∂xᵢ²
        dy_dxi = dy_dx[:, i:i + 1]
        d2y_dxi2 = grad(dy_dxi, x, create_graph=create_graph)[:, i:i + 1]
        laplacian_val = laplacian_val + d2y_dxi2

    return laplacian_val


def hessian_diag(y: torch.Tensor, x: torch.Tensor,
                 create_graph: bool = True) -> torch.Tensor:
    """
    Compute the diagonal of the Hessian: [∂²y/∂x₁², ..., ∂²y/∂x_d²].

    Useful for PDEs that need individual second-order partials
    (e.g., multi-asset Black-Scholes where each asset has its own σᵢ).

    Args:
        y: Output tensor, shape (N, 1).
        x: Input tensor, shape (N, d). Must have requires_grad=True.

    Returns:
        Tensor of shape (N, d) where column i = ∂²y/∂xᵢ².
    """
    d = x.shape[1]
    dy_dx = grad(y, x, create_graph=True)

    hess = torch.zeros_like(x)
    for i in range(d):
        dy_dxi = dy_dx[:, i:i + 1]
        d2y_dxi2 = grad(dy_dxi, x, create_graph=create_graph)[:, i:i + 1]
        hess[:, i:i + 1] = d2y_dxi2

    return hess


def gradient_norm_squared(y: torch.Tensor, x: torch.Tensor,
                          create_graph: bool = True) -> torch.Tensor:
    """
    Compute ‖∇_x y‖² = Σᵢ (∂y/∂xᵢ)².

    Used in HJB equation: the nonlinear term −λ‖∇u‖².

    Args:
        y: Output tensor, shape (N, 1).
        x: Input tensor, shape (N, d). Must have requires_grad=True.

    Returns:
        Tensor of shape (N, 1) containing ‖∇y‖².
    """
    dy_dx = grad(y, x, create_graph=create_graph)
    return torch.sum(dy_dx ** 2, dim=1, keepdim=True)
