"""
DGM Layer — Single gated layer of the Deep Galerkin Method network.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 2.2, Equation (2.4)
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

The DGM architecture uses LSTM-inspired gating to efficiently
represent high-dimensional PDE solutions. Each DGM layer has
four sub-transformations with gating:

For layer ℓ = 1, …, L with input x and current hidden state S^ℓ:

    Z^ℓ = σ( U^{z,ℓ} x + W^{z,ℓ} S^ℓ + b^{z,ℓ} )
    G^ℓ = σ( U^{g,ℓ} x + W^{g,ℓ} S¹  + b^{g,ℓ} )   ← uses S¹ !
    R^ℓ = σ( U^{r,ℓ} x + W^{r,ℓ} S^ℓ + b^{r,ℓ} )
    H^ℓ = σ( U^{h,ℓ} x + W^{h,ℓ} (S^ℓ ⊙ R^ℓ) + b^{h,ℓ} )
    S^{ℓ+1} = (1 − G^ℓ) ⊙ H^ℓ  +  Z^ℓ ⊙ S^ℓ

where σ = tanh (default activation throughout the paper).

Key design notes:
  - G^ℓ uses S¹ (the output of the very first layer), NOT S^ℓ.
    This is a residual/skip connection that helps gradient flow
    in deep networks.
  - Z^ℓ acts as a "forget gate" controlling how much of S^ℓ to keep.
  - R^ℓ is a "reset gate" applied element-wise before computing H.
  - G^ℓ controls the interpolation between H^ℓ and the gated S^ℓ.
"""

import torch
import torch.nn as nn


class DGMLayer(nn.Module):
    """
    Single DGM gated layer implementing Equation (2.4).

    This layer takes three inputs:
        x  : raw input features (t, x₁, …, x_d), shape (N, input_dim)
        S  : current hidden state S^ℓ, shape (N, hidden_dim)
        S1 : initial hidden state S¹, shape (N, hidden_dim)

    and produces:
        S_new : updated hidden state S^{ℓ+1}, shape (N, hidden_dim)

    Architecture per gate:
        Z = activation( Uz @ x + Wz @ S  + bz )
        G = activation( Ug @ x + Wg @ S1 + bg )   ← skip to S¹
        R = activation( Ur @ x + Wr @ S  + br )
        H = activation( Uh @ x + Wh @ (S ⊙ R) + bh )
        S_new = (1 − G) ⊙ H + Z ⊙ S
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        """
        Args:
            input_dim:  Dimension of raw input x = (t, x₁, …, x_d).
                        E.g., input_dim = d+1 for d spatial dimensions.
            hidden_dim: Width of hidden layers (M in paper). Default = 50.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # ── Z gate: controls how much of old state S^ℓ to keep ──
        # Z^ℓ = tanh( U_z · x + W_z · S^ℓ + b_z )
        self.Uz = nn.Linear(input_dim, hidden_dim)    # U^{z,ℓ}
        self.Wz = nn.Linear(hidden_dim, hidden_dim)   # W^{z,ℓ}

        # ── G gate: interpolation gate using S¹ (skip connection) ──
        # G^ℓ = tanh( U_g · x + W_g · S¹ + b_g )
        self.Ug = nn.Linear(input_dim, hidden_dim)    # U^{g,ℓ}
        self.Wg = nn.Linear(hidden_dim, hidden_dim)   # W^{g,ℓ}

        # ── R gate: reset gate applied to S^ℓ before computing H ──
        # R^ℓ = tanh( U_r · x + W_r · S^ℓ + b_r )
        self.Ur = nn.Linear(input_dim, hidden_dim)    # U^{r,ℓ}
        self.Wr = nn.Linear(hidden_dim, hidden_dim)   # W^{r,ℓ}

        # ── H: candidate new state ──
        # H^ℓ = tanh( U_h · x + W_h · (S^ℓ ⊙ R^ℓ) + b_h )
        self.Uh = nn.Linear(input_dim, hidden_dim)    # U^{h,ℓ}
        self.Wh = nn.Linear(hidden_dim, hidden_dim)   # W^{h,ℓ}

    def forward(self, x: torch.Tensor, S: torch.Tensor,
                S1: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for one DGM layer.

        Args:
            x:  Raw input, shape (N, input_dim).
            S:  Current hidden state S^ℓ, shape (N, hidden_dim).
            S1: Initial hidden state S¹ (from first layer),
                shape (N, hidden_dim).

        Returns:
            S_new: Updated state S^{ℓ+1}, shape (N, hidden_dim).

        Math (Equation 2.4):
            Z = tanh(Uz·x + Wz·S + bz)
            G = tanh(Ug·x + Wg·S1 + bg)
            R = tanh(Ur·x + Wr·S + br)
            H = tanh(Uh·x + Wh·(S⊙R) + bh)
            S_new = (1 − G) ⊙ H + Z ⊙ S
        """
        # ── Gate computations (all use tanh per paper) ──
        Z = torch.tanh(self.Uz(x) + self.Wz(S))       # Forget gate
        G = torch.tanh(self.Ug(x) + self.Wg(S1))      # Interpolation gate (uses S¹!)
        R = torch.tanh(self.Ur(x) + self.Wr(S))       # Reset gate
        H = torch.tanh(self.Uh(x) + self.Wh(S * R))   # Candidate state

        # ── State update ──
        # S^{ℓ+1} = (1 − G) ⊙ H + Z ⊙ S
        S_new = (1.0 - G) * H + Z * S

        return S_new
