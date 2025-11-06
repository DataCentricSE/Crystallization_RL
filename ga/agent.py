import random
import numpy as np
from tqdm import tqdm
from common.constants import SIMULATION_TIME_LIMIT


def run_simulation_with_chromosome(env, chromosome):
    """
    Runs the simulation environment with a given chromosome, applying the
    correct time limit (2.5h) and action truncation logic.
    """
    env.reset()
    temp_values = list(range(20, 51, 5))
    time_values = [x * 60 for x in [30, 45, 60, 75, 90, 105, 120]]
    total_time = 0
    effective_actions_count = 0

    # Handle the case of an empty chromosome
    if not chromosome:
        return 0

    for action in chromosome:
        temp_next = temp_values[action % 7]
        time_next = time_values[action // 7]

        # Determine if this step needs to be truncated
        if total_time + time_next >= SIMULATION_TIME_LIMIT:
            # Calculate the remaining time to fill up to the limit
            time_to_add = SIMULATION_TIME_LIMIT - total_time

            # Only add a step if there is actually time left
            if time_to_add > 0:
                env.time_vec.append(env.time_vec[-1] + time_to_add)
                env.temp_vec.append(temp_next)
                env.steps_taken += 1
                effective_actions_count += 1

            # Stop processing actions as the time limit is reached
            break
        else:
            # Perform the full action step
            env.time_vec.append(env.time_vec[-1] + time_next)
            env.temp_vec.append(temp_next)
            env.steps_taken += 1
            effective_actions_count += 1
            total_time = env.time_vec[-1]

    return effective_actions_count


def _initialize_population(cfg):
    population = []
    for _ in range(cfg["POPULATION_SIZE"]):
        while True:
            temp_values = list(range(20, 51, 5))
            time_values = [x * 60 for x in [30, 45, 60, 75, 90, 105, 120]]
            individual = []
            total_time = 0
            # Always generate at least MIN_SEQ_LEN actions
            for i in range(cfg["MIN_SEQ_LEN"]):
                # Find all actions that fit
                valid_actions = [
                    a
                    for a in range(cfg["ACTION_SPACE_SIZE"])
                    if total_time + time_values[a // 7] <= SIMULATION_TIME_LIMIT
                ]
                if not valid_actions:
                    break  # Not possible to add another action
                action = random.choice(valid_actions)
                temp_next = temp_values[action % 7]
                time_next = time_values[action // 7]
                individual.append(action)
                total_time += time_next
            # If we failed to get MIN_SEQ_LEN actions, retry
            if len(individual) < cfg["MIN_SEQ_LEN"]:
                continue
            # Optionally add more actions up to MAX_SEQ_LEN, but only if they fit
            while len(individual) < cfg["MAX_SEQ_LEN"]:
                valid_actions = [
                    a
                    for a in range(cfg["ACTION_SPACE_SIZE"])
                    if total_time + time_values[a // 7] <= SIMULATION_TIME_LIMIT
                ]
                if not valid_actions:
                    break
                action = random.choice(valid_actions)
                temp_next = temp_values[action % 7]
                time_next = time_values[action // 7]
                individual.append(action)
                total_time += time_next
            population.append(individual)
            break
    return population


def _fitness(individual, env_factory):
    """
    Calculates the fitness of an individual by running it through the
    simulation using the standardized helper function.
    """
    env = env_factory()

    # Use the unified runner to set up the environment state correctly
    actions = run_simulation_with_chromosome(env, individual)

    # If no actions were effectively taken, return a very low score
    if actions == 0:
        return -100

    # Calculate results, penalizing based on the number of actions
    return env.calculate_results(chromosome_length=actions, is_ga_evaluation=True)


def _selection(population, fitnesses, cfg):
    selected = []
    for _ in range(cfg["POPULATION_SIZE"]):
        idxs = random.sample(range(len(population)), cfg["TOURNAMENT_SIZE"])
        winner_idx = max(idxs, key=lambda i: fitnesses[i])
        selected.append(population[winner_idx])
    return selected


def _crossover(parent1, parent2, cfg):
    if random.random() < cfg["CROSSOVER_RATE"] and len(parent1) > 1 and len(parent2) > 1:
        point = random.randint(1, min(len(parent1), len(parent2)) - 1)
        return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]
    return parent1.copy(), parent2.copy()


def _mutate(individual, cfg):
    for i in range(len(individual)):
        if random.random() < cfg["MUTATION_RATE"]:
            individual[i] = random.randint(0, cfg["ACTION_SPACE_SIZE"] - 1)
    return individual


def run_ga(cfg, env_factory):
    """
    Pure GA run, fully sequential (no multiprocessing).
    Returns:
        best_individual, best_fitness, best_history, avg_history, per_gen_stats
    """
    population = _initialize_population(cfg)
    best_overall_individual = None
    best_overall_fitness = float("-inf")
    best_history, avg_history, per_gen_stats = [], [], []

    for gen in range(1, cfg["GENERATIONS"] + 1):
        fitnesses = [
            _fitness(ind, env_factory) for ind in tqdm(population, total=len(population), desc=f"Gen {gen} fitness")
        ]

        best_gen_fitness = float(np.max(fitnesses))
        avg_gen_fitness = float(np.mean(fitnesses))
        best_history.append(best_gen_fitness)
        avg_history.append(avg_gen_fitness)
        per_gen_stats.append((gen, best_gen_fitness, avg_gen_fitness))

        if best_gen_fitness > best_overall_fitness:
            best_overall_fitness = best_gen_fitness
            best_overall_individual = population[int(np.argmax(fitnesses))].copy()

        selected = _selection(population, fitnesses, cfg)
        next_generation = []
        while len(next_generation) < cfg["POPULATION_SIZE"]:
            p1, p2 = random.sample(selected, 2)
            o1, o2 = _crossover(p1, p2, cfg)
            next_generation.append(_mutate(o1, cfg))
            if len(next_generation) < cfg["POPULATION_SIZE"]:
                next_generation.append(_mutate(o2, cfg))
        population = next_generation[: cfg["POPULATION_SIZE"]]

    return best_overall_individual, best_overall_fitness, best_history, avg_history, per_gen_stats
