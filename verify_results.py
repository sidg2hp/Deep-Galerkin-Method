import sys
import os
import torch
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.dgm_network import DGMNetwork
from pde.heat_equation import HeatEquation
from pde.black_scholes import BlackScholesEquation

def check_heat():
    print("Checking Heat Equation...")
    try:
        pde = HeatEquation(nu=1.0, T=1.0)
        model = DGMNetwork(2, 50, 3)
        ckpt = torch.load('results/heat/checkpoint.pt', weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        t = torch.ones(100, 1) * 1.0
        x = torch.linspace(0, 1, 100).view(-1, 1)
        with torch.no_grad():
            tx = torch.cat([t, x], dim=1)
            f_pred = model(tx)
            f_exact = pde.exact_solution(t, x)
            
            error = torch.abs(f_pred - f_exact)
            rel_error = torch.norm(error) / torch.norm(f_exact)
            
        print(f"Heat L2 Rel Error at T=1: {rel_error.item():.4f}")
        print(f"Heat Max Abs Error at T=1: {error.max().item():.4f}")
    except Exception as e:
        print(f"Error checking Heat: {e}")

def check_bs():
    print("Checking Black-Scholes...")
    try:
        pde = BlackScholesEquation()
        model = DGMNetwork(2, 50, 3)
        ckpt = torch.load('results/black_scholes/checkpoint.pt', weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        t = torch.ones(100, 1) * 0.0 # mostly look at t=0 for option pricing
        x = torch.linspace(pde.S_lo, pde.S_hi, 100).view(-1, 1)
        with torch.no_grad():
            tx = torch.cat([t, x], dim=1)
            f_pred = model(tx)
            f_exact = pde.exact_solution(t, x)
            
            error = torch.abs(f_pred - f_exact)
            rel_error = torch.norm(error) / torch.norm(f_exact)
            
        print(f"BS L2 Rel Error at T=0: {rel_error.item():.4f}")
        print(f"BS Max Abs Error at T=0: {error.max().item():.4f}")
    except Exception as e:
        print(f"Error checking BS: {e}")

if __name__ == '__main__':
    check_heat()
    check_bs()
