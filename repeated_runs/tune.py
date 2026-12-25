"""Optuna search of the DQN and DDPG hyperparameters.

  python repeated_runs/tune.py dqn|ddpg [--trials 50] [--episodes 5000] [--jobs 6] [--out runs]

Every trial is trained with the TUNING_SEEDS, which are not used in the repeated runs (seeds 0-19).
Objective: noise-free reward of the saved agent with the best 100-episode moving average, mean of the tuning seeds;
0.01 x the moving average is added to break ties.
The first trials are known settings, the others are proposed by the TPE sampler:
  DQN:  the values of common/constants.py, with the original discount factor and with 0
  DDPG: settings/ddpg_start.json
The total reward of the episode is stored in every transition, as in dqn/main.py and ddpg/main.py. The learned value of an
episode of n steps is then R (1 + gamma + ... + gamma^(n-1)), so a large gamma favours longer episodes; the search therefore
covers discount factors from 0.
The trials run in parallel, so a repeated search does not propose exactly the same trials.
The best setting is written to OUT/<algorithm>_optuna_best.json; repeat_runs.py uses settings/<algorithm>.json.
"""
import argparse, csv, json, os, time

from repeat_runs import HERE, K, np, train

TUNING_SEEDS = (1000, 1001, 1002)


def space_dqn(t):
    return dict(lr=t.suggest_float("lr", 1e-4, 1e-2, log=True), gamma=t.suggest_float("gamma", 0.0, 0.999),
                tau=t.suggest_float("tau", 1e-3, 5e-2, log=True), batch_size=t.suggest_categorical("batch_size", [32, 64, 128]),
                replay_memory=t.suggest_categorical("replay_memory", [512, 1024, 2048, 4096, 8192]),
                eps_decay_episodes=t.suggest_int("eps_decay_episodes", 1000, 4000, step=200), eps_end=t.suggest_float("eps_end", 0.01, 0.1),
                layer1=t.suggest_int("layer1", 32, 256, step=32), layer2=t.suggest_int("layer2", 32, 256, step=32),
                layer3=t.suggest_int("layer3", 32, 256, step=32))


def space_ddpg(t):
    q = dict(lr_actor=t.suggest_float("lr_actor", 1e-5, 1e-2, log=True), lr_critic=t.suggest_float("lr_critic", 1e-5, 1e-2, log=True))
    for n in ("actor", "critic"):
        for i, (low, high) in enumerate(((32, 256), (64, 512), (32, 256)), 1):
            q[f"{n}_layer{i}"] = t.suggest_int(f"{n}_layer{i}", low, high, step=32)
    q.update(buffer_size=t.suggest_int("buffer_size", 10000, 100000, step=5000), batch_size=t.suggest_categorical("batch_size", [64, 128, 256, 512]),
             gamma=t.suggest_float("gamma", 0.0, 0.999), tau=t.suggest_float("tau", 0.001, 0.01),
             weight_decay=t.suggest_float("weight_decay", 0.0, 1e-4), noise_initial_sigma=t.suggest_float("noise_initial_sigma", 0.1, 0.5),
             noise_final_sigma=t.suggest_float("noise_final_sigma", 0.01, 0.1),
             noise_decay_episodes=t.suggest_int("noise_decay_episodes", 1000, 5000, step=500),
             warmup_transitions=t.suggest_int("warmup_transitions", 500, 2000, step=100))
    return q


def known_settings(algo):
    if algo == "dqn":
        q = dict(lr=K.LR, gamma=K.DQN_GAMMA, tau=K.DQN_TAU, batch_size=K.DQN_BATCH_SIZE, replay_memory=K.REPLAY_MEMORY,
                 eps_decay_episodes=K.EPS_DECAY_EPISODES, eps_end=K.EPS_END, layer1=64, layer2=128, layer3=64)
        return [q, dict(q, gamma=0.0)]
    with open(os.path.join(HERE, "settings", "ddpg_start.json")) as f:
        return json.load(f)


def search(algo, trials, episodes, jobs, out):
    import optuna
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from multiprocessing import get_context
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1, multivariate=True, constant_liar=True))
    [study.enqueue_trial(q) for q in known_settings(algo)]
    t0 = time.time(); open_trials, done, asked = {}, [], 0

    def ask():
        t = study.ask()
        return t, (space_dqn if algo == "dqn" else space_ddpg)(t)

    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        futures = {}
        while asked < trials or futures:
            while asked < trials and len(futures) <= max(0, jobs - len(TUNING_SEEDS)):
                t, hp = ask(); asked += 1; open_trials[t.number] = (t, hp, [])
                futures.update({pool.submit(train, (algo, s, hp, episodes, None)): t.number for s in TUNING_SEEDS})
            for f in wait(futures, return_when=FIRST_COMPLETED).done:
                n = futures.pop(f); t, hp, results = open_trials[n]; results.append(f.result())
                if len(results) < len(TUNING_SEEDS):
                    continue
                results.sort(key=lambda r: r[0]); errors = [r[-1] for r in results if r[-1]]
                rec = dict(trial=n, **hp)
                if errors:
                    study.tell(t, state=optuna.trial.TrialState.FAIL); print("trial", n, "FAILED\n", errors[0], flush=True)
                    rec.update(objective="failed")
                else:
                    pick = lambda policy, k: [float(x[k]) for r in results for x in r[2] if x["policy"] == policy]
                    best, final = pick("greedy_best_checkpoint", "reward"), pick("greedy_final_policy", "reward")
                    ma = [max(m["moving_average"] for m in r[3] if m["selected"]) for r in results]
                    value = float(np.mean(best) + 0.01 * np.mean(ma)); study.tell(t, value)
                    rec.update(objective=round(value, 4), best_agent_rewards=" ".join(f"{x:g}" for x in best),
                               final_agent_rewards=" ".join(f"{x:g}" for x in final), moving_averages=" ".join(f"{x:.2f}" for x in ma),
                               seeds_all_targets=int(sum(pick("greedy_best_checkpoint", "all_targets"))))
                done.append(rec); del open_trials[n]
                keys = list(max(done, key=len))
                with open(os.path.join(out, f"{algo}_optuna_trials.csv"), "w", newline="") as g:
                    w = csv.DictWriter(g, keys); w.writeheader(); w.writerows(sorted(done, key=lambda r: r["trial"]))
                print(f"[{time.time() - t0:.0f} s] trial {n}: {rec}", flush=True)
    b = study.best_trial
    with open(os.path.join(out, f"{algo}_optuna_best.json"), "w") as g:
        json.dump(dict(trial=b.number, objective=b.value, tuning_seeds=TUNING_SEEDS, episodes=episodes, trials=trials, hyperparameters=b.params), g, indent=1)
    print("best trial", b.number, b.value, b.params)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Optuna search of the hyperparameters")
    ap.add_argument("algo", choices=["dqn", "ddpg"])
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=6, help="number of parallel processes")
    ap.add_argument("--out", default="runs", help="output folder")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    search(args.algo, args.trials, args.episodes, args.jobs, args.out)
