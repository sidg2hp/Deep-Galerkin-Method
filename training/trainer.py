"""
DGM Trainer — Training loop for the Deep Galerkin Method.

═══════════════════════════════════════════════════════════════════
PAPER REFERENCE — Section 3
arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
═══════════════════════════════════════════════════════════════════

Training procedure:
  1. At each iteration, resample fresh Monte Carlo points
  2. Evaluate the DGM loss (interior + boundary + initial + penalty)
  3. Backpropagate and update using Adam optimizer
  4. Apply piecewise learning rate schedule

"We use the Adam optimizer with a learning rate schedule that
starts at 1e-4, increases to 5e-4, and then decays to 1e-7."

Hardware optimization:
  - torch.compile() for RTX 3050 acceleration (optional)
  - torch.cuda.amp for mixed precision (when beneficial)
"""

import torch
import torch.nn as nn
import time
import os
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from models.dgm_network import DGMNetwork
from sampling.monte_carlo_sampler import MonteCarloSampler
from losses.pde_loss import compute_pde_loss, compute_navier_stokes_loss
from pde.base_pde import BasePDE


class DGMTrainer:
    """
    Training loop for DGM PDE solvers.

    Handles:
      - Fresh Monte Carlo resampling each iteration
      - Adam optimizer with piecewise LR schedule
      - Optional torch.compile and mixed precision
      - Loss logging and checkpoint saving

    Args:
        model:     DGM network (or list of networks for NS).
        pde:       PDE problem instance.
        config:    Configuration object (DGMConfig or subclass).
        device:    torch.device.
    """

    def __init__(self, model, pde: BasePDE, config, device: torch.device):
        self.pde = pde
        self.config = config
        self.device = device

        # Handle single model or multi-model (Navier-Stokes)
        if isinstance(model, (list, tuple)):
            self.models = list(model)
            self.is_multi_model = True
        else:
            self.models = [model]
            self.is_multi_model = False

        # Move all models to device
        for m in self.models:
            m.to(device)

        # Optional: torch.compile for RTX 3050 acceleration
        if config.use_compile:
            try:
                self.models = [torch.compile(m) for m in self.models]
                print("[DGM] torch.compile enabled")
            except Exception as e:
                print(f"[DGM] torch.compile failed, using eager mode: {e}")

        # Collect all parameters for the optimizer
        all_params = []
        for m in self.models:
            all_params.extend(m.parameters())

        # Adam optimizer (Section 3)
        self.optimizer = torch.optim.Adam(all_params, lr=config.lr_schedule[0][1])

        # Learning rate schedule
        self.lr_schedule = config.lr_schedule

        # Monte Carlo sampler
        x_lo, x_hi = pde.domain_bounds()
        self.sampler = MonteCarloSampler(
            spatial_dim=pde.spatial_dim,
            T=pde.T,
            x_lo=x_lo,
            x_hi=x_hi,
            device=device,
        )

        # Mixed precision scaler
        self.use_amp = config.use_amp and device.type == 'cuda'
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.scaler = None

        # Loss history
        self.loss_history: List[Dict[str, float]] = []

    def _get_lr(self, iteration: int) -> float:
        """
        Get learning rate for current iteration from piecewise schedule.

        The schedule is a list of (iteration, lr) breakpoints.
        At each breakpoint, the LR changes to the specified value.
        """
        lr = self.lr_schedule[0][1]
        for step, new_lr in self.lr_schedule:
            if iteration >= step:
                lr = new_lr
            else:
                break
        return lr

    def _update_lr(self, iteration: int):
        """Update optimizer learning rate based on piecewise schedule."""
        lr = self._get_lr(iteration)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def train(self, n_iterations: Optional[int] = None,
              checkpoint_dir: Optional[str] = None) -> List[Dict[str, float]]:
        """
        Main training loop.

        Args:
            n_iterations: Override config n_iterations if provided.
            checkpoint_dir: Directory to save checkpoints. None = no saving.

        Returns:
            List of loss dictionaries (one per logged iteration).
        """
        n_iter = n_iterations or self.config.n_iterations

        if checkpoint_dir and not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        # Set all models to training mode
        for m in self.models:
            m.train()

        print(f"\n[DGM] Training for {n_iter} iterations")
        print(f"[DGM] Interior samples: {self.config.n_interior}")
        print(f"[DGM] Boundary samples: {self.config.n_boundary}")
        print(f"[DGM] Initial samples:  {self.config.n_initial}")
        print(f"[DGM] AMP enabled: {self.use_amp}")
        print(f"[DGM] Device: {self.device}")
        print()

        start_time = time.time()

        pbar = tqdm(range(n_iter), desc="Training", ncols=100)
        for iteration in pbar:
            # ── Step 1: Update learning rate ──
            self._update_lr(iteration)

            # ── Step 2: Fresh Monte Carlo samples (Section 2.3) ──
            t_int, x_int = self.sampler.sample_interior(self.config.n_interior)

            if self.config.n_boundary > 0:
                t_bc, x_bc = self.sampler.sample_boundary_vectorized(
                    self.config.n_boundary
                )
            else:
                t_bc = torch.zeros(1, 1, device=self.device, requires_grad=True)
                x_bc = torch.zeros(1, self.pde.spatial_dim, device=self.device,
                                   requires_grad=True)

            # Initial or terminal condition samples
            if self.pde.uses_terminal_condition():
                t_ic, x_ic = self.sampler.sample_terminal(self.config.n_initial)
            else:
                t_ic, x_ic = self.sampler.sample_initial(self.config.n_initial)

            # ── Step 3: Compute loss ──
            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    losses = self._compute_loss(
                        t_int, x_int, t_bc, x_bc, t_ic, x_ic
                    )
                    total_loss = losses['total']

                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses = self._compute_loss(
                    t_int, x_int, t_bc, x_bc, t_ic, x_ic
                )
                total_loss = losses['total']

                # ── Step 4: Backpropagate and update ──
                total_loss.backward()
                self.optimizer.step()

            # ── Step 5: Logging ──
            if iteration % self.config.log_interval == 0:
                loss_dict = {k: v.item() for k, v in losses.items()}
                loss_dict['iteration'] = iteration
                loss_dict['lr'] = self._get_lr(iteration)
                self.loss_history.append(loss_dict)

                elapsed = time.time() - start_time
                pbar.set_postfix({
                    'loss': f"{loss_dict['total']:.4e}",
                    'int': f"{loss_dict['interior']:.4e}",
                    'lr': f"{loss_dict['lr']:.1e}",
                    'time': f"{elapsed:.0f}s",
                })

            # ── Step 6: Checkpoint ──
            if (checkpoint_dir and
                    iteration > 0 and
                    iteration % self.config.save_interval == 0):
                self.save_checkpoint(
                    os.path.join(checkpoint_dir, f"ckpt_{iteration}.pt"),
                    iteration
                )

        elapsed = time.time() - start_time
        print(f"\n[DGM] Training complete in {elapsed:.1f}s")
        print(f"[DGM] Final loss: {self.loss_history[-1]['total']:.6e}")

        return self.loss_history

    def _compute_loss(
            self, t_int, x_int, t_bc, x_bc, t_ic, x_ic
    ) -> Dict[str, torch.Tensor]:
        """Dispatch to correct loss function based on PDE type."""
        if self.is_multi_model:
            # Navier-Stokes: 3 models (u, v, p)
            return compute_navier_stokes_loss(
                self.models[0], self.models[1], self.models[2],
                self.pde, t_int, x_int, t_bc, x_bc, t_ic, x_ic
            )
        else:
            return compute_pde_loss(
                self.models[0], self.pde,
                t_int, x_int, t_bc, x_bc, t_ic, x_ic
            )

    def save_checkpoint(self, path: str, iteration: int):
        """Save model checkpoint."""
        state = {
            'iteration': iteration,
            'loss_history': self.loss_history,
            'optimizer_state': self.optimizer.state_dict(),
        }
        for i, m in enumerate(self.models):
            # Handle compiled models
            model_to_save = m._orig_mod if hasattr(m, '_orig_mod') else m
            state[f'model_{i}_state'] = model_to_save.state_dict()

        torch.save(state, path)
        print(f"[DGM] Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> int:
        """Load model checkpoint. Returns the iteration number."""
        state = torch.load(path, map_location=self.device)

        for i, m in enumerate(self.models):
            model_to_load = m._orig_mod if hasattr(m, '_orig_mod') else m
            model_to_load.load_state_dict(state[f'model_{i}_state'])

        self.optimizer.load_state_dict(state['optimizer_state'])
        self.loss_history = state.get('loss_history', [])

        iteration = state['iteration']
        print(f"[DGM] Checkpoint loaded from iteration {iteration}")
        return iteration

    @torch.no_grad()
    def evaluate(self, n_eval: int = 10000) -> Optional[float]:
        """
        Evaluate error against exact solution (if available).

        Returns relative L2 error, or None if no exact solution.
        """
        if not self.pde.has_exact_solution():
            return None

        for m in self.models:
            m.eval()

        t_eval, x_eval = self.sampler.sample_interior(n_eval)

        if self.is_multi_model:
            txy = torch.cat([t_eval, x_eval], dim=1)
            u_pred = self.models[0](txy)
            v_pred = self.models[1](txy)
            p_pred = self.models[2](txy)
            f_pred = torch.cat([u_pred, v_pred, p_pred], dim=1)
        else:
            tx = torch.cat([t_eval, x_eval], dim=1)
            f_pred = self.models[0](tx)

        u_exact = self.pde.exact_solution(t_eval, x_eval)

        # Relative L2 error
        error = torch.norm(f_pred - u_exact) / (torch.norm(u_exact) + 1e-10)

        for m in self.models:
            m.train()

        return error.item()
