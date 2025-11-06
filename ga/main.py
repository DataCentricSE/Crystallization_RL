from common.constants import CONFIG
from ga.crystallization_env import CrystallizationEnv
from common.save_utils import save_best_individual
from common.plot_utils import plot_ga_convergence, visualize_ga_best_solution
from ga.agent import run_ga


def env_factory():
    return CrystallizationEnv()


def main():
    best_individual, best_fitness, best_hist, avg_hist, _ = run_ga(CONFIG, env_factory)

    print("\n--- Genetic Algorithm Finished ---")
    print(f"Best individual found: {best_individual}")
    print(f"With fitness: {best_fitness:.4f}")

    save_best_individual(best_individual, best_fitness)

    plot_ga_convergence(
        generations=range(1, CONFIG["GENERATIONS"] + 1),
        best_fitness_history=best_hist,
        avg_fitness_history=avg_hist,
        filename_prefix="ga_fitness_convergence",
        add_timestamp=False,
    )

    visualize_ga_best_solution(
        best_individual=best_individual,
        filename_prefix="ga_best_solution_plot",
        add_timestamp=False,
    )


if __name__ == "__main__":
    main()
