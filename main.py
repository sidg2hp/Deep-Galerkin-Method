"""
DGM: Deep Galerkin Method — Main Entry Point

Usage:
    python main.py --pde heat
    python main.py --pde burgers
    python main.py --pde black_scholes
    python main.py --pde hjb
    python main.py --pde american_option
    python main.py --pde american_option --spatial_dim 100
    python main.py --pde navier_stokes
    python main.py --pde heat --n_iterations 5000
    python main.py --all                # Run all PDEs + generate Table 2
    python main.py --all --n_iterations 1000   # Quick sweep

Reference: arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        description="DGM: Deep Galerkin Method for Solving PDEs",
        epilog="Paper: arXiv:1708.07469v5 (Sirignano & Spiliopoulos, 2018)",
    )
    parser.add_argument(
        "--pde", type=str, default=None,
        choices=["heat", "burgers", "black_scholes", "hjb",
                 "american_option", "navier_stokes"],
        help="PDE to solve."
    )
    parser.add_argument(
        "--n_iterations", type=int, default=None,
        help="Override number of training iterations."
    )
    parser.add_argument(
        "--spatial_dim", type=int, default=None,
        help="Override spatial dimension (American option only)."
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all PDE experiments and generate Table 2."
    )

    args = parser.parse_args()

    if args.all:
        run_all(args.n_iterations)
        return

    if args.pde is None:
        parser.print_help()
        return

    if args.pde == "heat":
        from experiments.run_heat_equation import run_heat_equation
        run_heat_equation(n_iterations=args.n_iterations)

    elif args.pde == "burgers":
        from experiments.run_burgers import run_burgers
        run_burgers(n_iterations=args.n_iterations)

    elif args.pde == "black_scholes":
        from experiments.run_black_scholes import run_black_scholes
        run_black_scholes(n_iterations=args.n_iterations)

    elif args.pde == "hjb":
        from experiments.run_hjb import run_hjb
        run_hjb(n_iterations=args.n_iterations)

    elif args.pde == "american_option":
        from experiments.run_american_option import run_american_option
        run_american_option(n_iterations=args.n_iterations,
                            spatial_dim=args.spatial_dim)

    elif args.pde == "navier_stokes":
        from experiments.run_navier_stokes import run_navier_stokes
        run_navier_stokes(n_iterations=args.n_iterations)


def run_all(n_iterations=None):
    """
    Run all PDE experiments and generate Table 2 summary.
    Reproduces all paper figures and tables.
    """
    from utils.plotting import generate_error_summary_table

    table2_results = {}

    # 1. Heat Equation
    print("\n" + "=" * 70)
    print("RUNNING: Heat Equation")
    print("=" * 70)
    from experiments.run_heat_equation import run_heat_equation
    _, _, _, heat_info = run_heat_equation(n_iterations=n_iterations)
    table2_results['Heat'] = heat_info

    # 2. Burgers (Fig 4, 5)
    print("\n" + "=" * 70)
    print("RUNNING: Burgers' Equation (Fig 4, 5)")
    print("=" * 70)
    from experiments.run_burgers import run_burgers
    run_burgers(n_iterations=n_iterations)
    # Burgers has no exact solution, so Table 2 entry is manual
    table2_results['Burgers'] = {
        'dim': 1, 'n_iterations': n_iterations or 50000,
        'final_loss': 0.0, 'rel_l2_error': None, 'training_time': 0.0,
    }

    # 3. Black-Scholes
    print("\n" + "=" * 70)
    print("RUNNING: Black-Scholes (European)")
    print("=" * 70)
    from experiments.run_black_scholes import run_black_scholes
    _, _, _, bs_info = run_black_scholes(n_iterations=n_iterations)
    table2_results['Black-Scholes'] = bs_info

    # 4. HJB (Fig 6, 7)
    print("\n" + "=" * 70)
    print("RUNNING: HJB Equation (21-D, Fig 6, 7)")
    print("=" * 70)
    from experiments.run_hjb import run_hjb
    _, hjb_hist, hjb_err = run_hjb(n_iterations=n_iterations)
    table2_results['HJB (21-D)'] = {
        'dim': 21, 'n_iterations': n_iterations or 50000,
        'final_loss': hjb_hist[-1]['total'],
        'rel_l2_error': hjb_err, 'training_time': 0.0,
    }

    # 5. American Option (Fig 2, 3, Table 1) — single dim for speed
    print("\n" + "=" * 70)
    print("RUNNING: American Option (20-D, Fig 2, 3)")
    print("=" * 70)
    from experiments.run_american_option import run_american_option
    run_american_option(n_iterations=n_iterations, spatial_dim=20)
    table2_results['American (20-D)'] = {
        'dim': 20, 'n_iterations': n_iterations or 100000,
        'final_loss': 0.0, 'rel_l2_error': None, 'training_time': 0.0,
    }

    # 6. Navier-Stokes
    print("\n" + "=" * 70)
    print("RUNNING: Navier-Stokes (2D)")
    print("=" * 70)
    from experiments.run_navier_stokes import run_navier_stokes
    _, _, _, ns_info = run_navier_stokes(n_iterations=n_iterations)
    table2_results['Navier-Stokes'] = ns_info

    # Table 2
    generate_error_summary_table(table2_results,
                                 save_path="results/table2_summary.png",
                                 title="DGM Results — Error Summary (Table 2)")

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("Results saved to results/ subdirectories")
    print("=" * 70)


if __name__ == "__main__":
    main()
