"""
DGM Network — Full Deep Galerkin Method neural network.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 2.2, Equation (2.4)
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

The complete DGM network stacks L gated layers as follows:

Let x = (t, x₁, …, x_d) be the input (dimension = d+1).

    Step 1 — Initial encoding:
        S¹ = tanh( W¹ · x + b¹ )

    Step 2 — L DGM gated layers (ℓ = 1, …, L):
        S^{ℓ+1} = DGMLayer(x, S^ℓ, S¹)

    Step 3 — Output projection:
        f(t, x; θ) = W_out · S^{L+1} + b_out

Default (Section 3 of paper):
    L = 3 layers, M = 50 hidden units, tanh activation.

This architecture is designed for solving PDEs where the output f
approximates the solution u(t, x). The gated structure helps
capture complex dependencies in high-dimensional spaces.
"""

import torch
import torch.nn as nn
from typing import Optional
from models.dgm_layer import DGMLayer


class DGMNetwork(nn.Module):
    """
    Deep Galerkin Method (DGM) Neural Network.

    Stacks L DGMLayer modules with an initial encoding layer and
    a final linear output projection.

    The network takes input x = (t, x₁, …, x_d) of dimension
    input_dim = d + 1 and outputs a scalar f(t, x; θ) ∈ ℝ.

    Architecture:
        S¹       = tanh(W¹ · x + b¹)           [input → hidden]
        S^{ℓ+1}  = DGMLayer(x, S^ℓ, S¹)        [for ℓ = 1, …, L]
        f(t,x;θ) = W_out · S^{L+1} + b_out     [hidden → output]

    Args:
        input_dim:  Dimension of the input x. For a PDE with d spatial
                    dimensions, input_dim = d + 1 (time + space).
        hidden_dim: Width of hidden state (M in paper). Default: 50.
        n_layers:   Number of DGM gated layers (L in paper). Default: 3.
        output_dim: Dimension of output. Default: 1 (scalar PDE solution).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 50,
                 n_layers: int = 3, output_dim: int = 1,
                 input_min: Optional[torch.Tensor] = None,
                 input_max: Optional[torch.Tensor] = None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.output_dim = output_dim

        # Input normalization buffers (Section 3 recommendation)
        if input_min is None:
            input_min = torch.zeros(input_dim)
        if input_max is None:
            input_max = torch.ones(input_dim)
        
        self.register_buffer('input_min', input_min)
        self.register_buffer('input_max', input_max)

        # ── Step 1: Initial encoding layer ──
        # S¹ = tanh(W¹ · x + b¹)
        # Maps from input_dim → hidden_dim
        self.initial_layer = nn.Linear(input_dim, hidden_dim)

        # ── Step 2: Stack of L DGM gated layers ──
        # Each layer: (x, S^ℓ, S¹) → S^{ℓ+1}
        self.dgm_layers = nn.ModuleList([
            DGMLayer(input_dim, hidden_dim) for _ in range(n_layers)
        ])

        # ── Step 3: Output projection ──
        # f(t, x; θ) = W_out · S^{L+1} + b_out
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the DGM network with input normalization.
        """
        # Step 0: Normalize input to [-1, 1]
        # x_norm = 2 * (x - min) / (max - min) - 1
        x_norm = 2.0 * (x - self.input_min) / (self.input_max - self.input_min + 1e-8) - 1.0

        # Step 1: Initial encoding
        S1 = torch.tanh(self.initial_layer(x_norm))

        # Step 2: Pass through L DGM layers
        S = S1
        for layer in self.dgm_layers:
            S = layer(x_norm, S, S1)

        # Step 3: Output projection
        f = self.output_layer(S)

        return f
