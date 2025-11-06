import os
import argparse

from common.save_utils import load_figure_pickle
from common.plot_utils import plot_training_rewards, plot_ga_convergence

# Example usage:
#   Reload and resave the figure as an image:
#     python replot_training_rewards.py --mode reload --pickle_path path/to/fig.fig.pickle --output_folder path/to/output --new_file_name improved_plot
#
#   Rerun plot_training_rewards with new data:
#     python replot_training_rewards.py --mode rerun --plot_type training --pickle_path path/to/rewards.fig.pickle --output_folder path/to/output --new_file_name improved_rewards --rewards path/to/rewards.npy [--eps_values path/to/eps.npy] [--window_size 50]
#
#   Rerun plot_ga_convergence with new data:
#     python replot_training_rewards.py --mode rerun --plot_type ga_convergence --pickle_path path/to/ga_convergence.fig.pickle --output_folder path/to/output --new_file_name improved_ga --generations path/to/generations.npy --best_fitness path/to/best_fitness.npy --avg_fitness path/to/avg_fitness.npy


def main():
    parser = argparse.ArgumentParser(
        description="Reload a pickled matplotlib figure or rerun a plot with new data. Supports both training rewards and GA convergence plots."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["reload", "rerun"],
        required=True,
        help='Choose "reload" to just reload and resave the figure, or "rerun" to rerun a plot with new data/styling.',
    )
    parser.add_argument(
        "--plot_type",
        type=str,
        choices=["training", "ga_convergence"],
        default="training",
        help="Type of plot to rerun (only used in rerun mode)",
    )
    parser.add_argument("--pickle_path", type=str, required=True, help="Path to the .fig.pickle file")
    parser.add_argument("--output_folder", type=str, required=True, help="Folder to save the new plot")
    parser.add_argument("--new_file_name", type=str, default="improved_plot", help="Filename prefix for the new plot")
    # Training rewards args
    parser.add_argument(
        "--rewards",
        type=str,
        default=None,
        help="(rerun mode, training) Path to a .npy or .npz file with rewards array",
    )
    parser.add_argument(
        "--eps_values",
        type=str,
        default=None,
        help="(rerun mode, training) Path to a .npy or .npz file with epsilon values",
    )
    parser.add_argument(
        "--window_size", type=int, default=None, help="(rerun mode, training) Window size for moving average"
    )
    # GA convergence args
    parser.add_argument(
        "--generations",
        type=str,
        default=None,
        help="(rerun mode, ga_convergence) Path to .npy file with generations array",
    )
    parser.add_argument(
        "--best_fitness",
        type=str,
        default=None,
        help="(rerun mode, ga_convergence) Path to .npy file with best fitness history",
    )
    parser.add_argument(
        "--avg_fitness",
        type=str,
        default=None,
        help="(rerun mode, ga_convergence) Path to .npy file with avg fitness history",
    )
    args = parser.parse_args()

    if args.mode == "reload":
        fig = load_figure_pickle(args.pickle_path)
        output_path = os.path.join(args.output_folder, args.new_file_name + ".png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Figure re-saved to {output_path}")
    elif args.mode == "rerun":
        import numpy as np

        if args.plot_type == "training":
            if not args.rewards:
                raise ValueError("--rewards is required in rerun mode for training plot.")
            rewards = np.load(args.rewards)
            eps_values = None
            if args.eps_values:
                eps_values = np.load(args.eps_values)
            window_size = args.window_size if args.window_size else 50
            plot_training_rewards(
                rewards=rewards,
                eps_values=eps_values,
                window_size=window_size,
                save_folder=args.output_folder,
                file_name=args.new_file_name,
            )
            print(f"plot_training_rewards rerun and saved to {args.output_folder}")
        elif args.plot_type == "ga_convergence":
            if not (args.generations and args.best_fitness and args.avg_fitness):
                raise ValueError(
                    "--generations, --best_fitness, and --avg_fitness are required in rerun mode for ga_convergence plot."
                )

            generations = np.load(args.generations)
            best_fitness = np.load(args.best_fitness)
            avg_fitness = np.load(args.avg_fitness)
            plot_ga_convergence(
                generations=generations,
                best_fitness_history=best_fitness,
                avg_fitness_history=avg_fitness,
                save_folder=args.output_folder,
                filename_prefix=args.new_file_name,
                add_timestamp=False,
            )
            print(f"plot_ga_convergence rerun and saved to {args.output_folder}")


if __name__ == "__main__":
    main()
