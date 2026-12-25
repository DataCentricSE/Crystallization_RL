"""Training of the DQN, DDPG and GA with several random seeds (0, 1, 2, ...).

  python repeated_runs/repeat_runs.py check                               # fast model vs. original model
  python repeated_runs/repeat_runs.py dqn    --seeds 20 --jobs 6          # settings/dqn.json
  python repeated_runs/repeat_runs.py ddpg   --seeds 20 --jobs 6          # settings/ddpg.json
  python repeated_runs/repeat_runs.py ga     --seeds 20 --jobs 6          # CONFIG in common/constants.py
  python repeated_runs/repeat_runs.py verify --jobs 6 --out repeated_runs/results   # all reported profiles with the original model

The environments, the reward, the CSD targets and the training loops are those of the dqn/, ddpg/ and ga/ folders;
only the process simulation is replaced by the fast version (fast_model.py).
train_time_s is the wall-clock time of one training process, without imports and Numba compilation.
"""
import argparse, csv, glob, json, os, random, time, traceback
from multiprocessing import get_context

from fast_model import K, TARGET, check, fast_solve, np, simulate, simulate_original, start_clock

HERE = os.path.dirname(os.path.abspath(__file__))
EPISODES = 5000
STEM = {"dqn": "dqn_optuna", "ddpg": "ddpg_optuna", "ga": "ga_paper"}  # names of the output files


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)


def met(D):
    return [int(x >= t) for x, t in zip(D, TARGET)]


def row(algo, seed, kind, reward, D, env_t, env_T):
    return dict(algo=algo, config=STEM[algo].split("_")[1], seed=seed, policy=kind, reward=round(float(reward), 3),
                Dv10=round(D[0], 2), Dv50=round(D[1], 2), Dv90=round(D[2], 2), all_targets=int(sum(met(D)) == 3),
                time_s=" ".join(f"{x:.10g}" for x in env_t), temp_C=" ".join(f"{x:.10g}" for x in env_T))


def timed(rows, seconds):
    return [dict(r, train_time_s=round(seconds, 1)) for r in rows]


class ModelStore:
    """Agents saved during training (OUT/models/<algo>/s<seed>_<kind>.pth): the best one of every block of BLOCK episodes by the
    100-episode moving average of the reward, the one at the training length of constants.py (DQN), and the final one.
    best1000 is the best agent of episodes 1-1000, best2000 that of 1001-2000, and so on.
    The best agent of the whole training is the block agent with the highest moving average."""
    BLOCK = 1000

    def __init__(self, algo, seed, net, episodes, out, extra=()):
        self.seed, self.net, self.N, self.extra = seed, net, episodes, extra
        self.top = None; self.saved = []; self.dir = out and os.path.join(out, "models", algo)
        if out:
            os.makedirs(self.dir, exist_ok=True)

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

    def write(self, kind, episode, average, state):
        import torch
        if self.dir:
            torch.save(dict(state_dict=state, seed=self.seed, episode=episode, moving_average=average, kind=kind),
                       os.path.join(self.dir, f"s{self.seed:02d}_{kind}.pth"))
        self.saved.append((kind, episode, average, state))

    def update(self, ep, rewards):
        """call after the learning step of episode ep (counted from 0)"""
        average = float(np.mean(rewards[-100:]))
        if len(rewards) >= 100 and (self.top is None or average > self.top[1]):
            self.top = (ep, average, self.state())
        if ((ep + 1) % self.BLOCK == 0 or ep == self.N - 1) and self.top:
            self.write(f"best{ep + 1:04d}", self.top[0] + 1, self.top[1], self.top[2])
            self.top = None
        if ep + 1 in self.extra:
            self.write(f"ep{ep + 1}", ep + 1, average, self.state())
        if ep == self.N - 1:
            self.write("final", ep + 1, average, self.state())

    def evaluate(self, algo, env, greedy):
        """noise-free episode of every saved agent; the main rows and the table of all saved agents"""
        blocks = [m for m in self.saved if m[0].startswith("best")]
        best = max(blocks, key=lambda m: m[2]) if blocks else None
        main, every = [], []
        for kind, episode, average, state in self.saved:
            self.net.load_state_dict(state); r = greedy()
            x = row(algo, self.seed, "greedy_final_policy", r, env.D, env.time_vec, env.temp_vec)
            x.update(agent_episode=episode)
            every.append(dict(x, policy=kind, moving_average=round(average, 3), selected=int(best is not None and kind == best[0])))
            if kind == "final":
                main.append(x)
            elif kind.startswith("ep"):
                main.append(dict(x, policy=f"greedy_episode_{episode}"))
            if best is not None and kind == best[0]:
                main.append(dict(x, policy="greedy_best_checkpoint"))
        return main, every


def setup_dqn(hp):
    """dqn/agent.py with the hyperparameters hp"""
    import torch.nn as nn
    import torch.nn.functional as F
    import dqn.agent as A

    class DQN(nn.Module):
        def __init__(self, n_observations, n_actions):
            super().__init__()
            self.fc1 = nn.Linear(n_observations, hp["layer1"]); self.fc2 = nn.Linear(hp["layer1"], hp["layer2"])
            self.fc3 = nn.Linear(hp["layer2"], hp["layer3"]); self.fc4 = nn.Linear(hp["layer3"], n_actions)

        def forward(self, x):
            return self.fc4(F.relu(self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))))

    A.DQN = DQN
    A.LR, A.DQN_GAMMA, A.DQN_TAU, A.DQN_BATCH_SIZE = hp["lr"], hp["gamma"], hp["tau"], hp["batch_size"]
    A.REPLAY_MEMORY, A.EPS_DECAY_EPISODES, A.EPS_END = hp["replay_memory"], hp["eps_decay_episodes"], hp["eps_end"]


def run_dqn(seed, hp, N, out):
    set_seed(seed); setup_dqn(hp)
    import torch
    import dqn.crystallization_env as E
    E.CrystallizationEnv.solve_dynamics = fast_solve
    E.CrystallizationEnv.calculate_results = lambda self: self.reward(*self.D, self.steps_taken)
    env = E.CrystallizationEnv(); ag = env.agent
    ten = lambda o: torch.tensor(np.array(o), dtype=torch.float32, device=ag.device).unsqueeze(0)
    store = ModelStore("dqn", seed, ag.policy_net, N, out, (K.NUM_EPISODES_DQN,) if N > K.NUM_EPISODES_DQN else ())

    def greedy():
        s = ten(env.reset()); done = False
        while not done:
            with torch.no_grad():
                a = ag.policy_net(s).max(1)[1].item()
            o, r, done = env.step(a); s = ten(o)
        return r

    rewards = []; best = None; t0 = start_clock()
    for ep in range(N):  # same loop as dqn/main.py
        s = ten(env.reset()); done = False; ag.episode_done = ep; tr = []
        while not done:
            a = ag.select_action(s); o, r, done = env.step(a.item()); s2 = ten(o)
            tr.append((s, a, None if done else s2)); s = s2
        for s_, a_, n_ in tr:  # the total reward is stored in every transition
            ag.remember(s_, a_, n_, torch.tensor([float(r)], device=ag.device))
        for _ in tr:
            ag.optimize_model(); ag.update_target_network()
        rewards.append(r)
        if best is None or r > best["reward"]:
            best = dict(row("dqn", seed, "best_training_episode", r, env.D, env.time_vec, env.temp_vec), agent_episode=ep + 1)
        store.update(ep, rewards)
    train = time.perf_counter() - t0
    main, every = store.evaluate("dqn", env, greedy)
    return seed, rewards, timed([best] + main, train), every


def ddpg_agent_settings(p):
    q = {k: v for k, v in p.items() if not k.startswith(("actor_layer", "critic_layer"))}
    return dict(q, noise_type="gaussian", **{f"{n}_hidden_sizes": [p[f"{n}_layer{i}"] for i in (1, 2, 3)] for n in ("actor", "critic")})


def greedy_ddpg(env, ag):
    import torch
    from common.utils import scale_action
    s = env.reset(); env.stopped_early = False; done = False; k = 0; ag.actor_local.eval()
    while not done:
        with torch.no_grad():
            a = ag.actor_local(torch.from_numpy(s).float().unsqueeze(0).to(next(ag.actor_local.parameters()).device))
        a = a.cpu().numpy().squeeze()
        if k == 0:
            a[2] = 1.0
        s, r, done, _ = env.step(scale_action(a)); k += 1
    ag.actor_local.train()
    return r


def run_ddpg(seed, hp, N, out):
    set_seed(seed)
    import ddpg.crystallization_env as E
    from common.utils import scale_action, unscale_action
    from ddpg_agent import OptimizedDDPGAgent
    E.CrystallizationEnv.solve_dynamics = fast_solve
    E.CrystallizationEnv.calculate_results = lambda self: self.reward(*self.D, self.steps_taken, self.time_vec[-1])
    env = E.CrystallizationEnv()
    ag = OptimizedDDPGAgent(K.STATE_SIZE, K.ACTION_SIZE, ddpg_agent_settings(hp))
    rewards = []; best = None; t0 = start_clock()
    store = ModelStore("ddpg", seed, ag.actor_local, N, out)
    for ep in range(N):  # same loop as ddpg/main.py
        s = env.reset(); done = False; tr = []
        while not done:
            a = ag.act(s)
            if not np.all(np.isfinite(a)):  # a diverged actor would never end the episode
                raise FloatingPointError("the actor returned NaN, the training diverged")
            if not tr:
                a[2] = 1.0
            s2, r, done, adj = env.step(scale_action(a))
            tr.append((s, unscale_action(adj), s2, done)); s = s2
        early = env.final_time < K.SIMULATION_TIME_LIMIT
        rewards.append(r)
        if best is None or r > best["reward"]:
            best = dict(row("ddpg", seed, "best_training_episode", r, env.D, env.time_vec, env.temp_vec), agent_episode=ep + 1)
        for s_, a_, n_, d_ in tr:  # the total reward is stored in every transition
            ag.step(s_, a_, r, n_, d_, early)
        ag.noise.update(ep)
        store.update(ep, rewards)
    train = time.perf_counter() - t0
    main, every = store.evaluate("ddpg", env, lambda: greedy_ddpg(env, ag))
    return seed, rewards, timed([best] + main, train), every


def run_ga(seed, *_):
    set_seed(seed)
    import ga.agent as G
    import ga.crystallization_env as E

    def fitness(ind, _):
        env = E.CrystallizationEnv.__new__(E.CrystallizationEnv); env.reset()
        k = G.run_simulation_with_chromosome(env, ind)
        if k == 0:
            return -100
        t = env.time_vec[-1] if env.time_vec[-1] < 9000 else 9000
        env.time_vec[-1] = t; env.time_vec += [10800, 18000]; env.temp_vec += [20, 20]
        fitness.last = (simulate(env.time_vec, env.temp_vec), env.time_vec, env.temp_vec)
        return env.reward(*fitness.last[0], k)

    G._fitness = fitness
    t0 = start_clock()
    ind, fit, hist, _, _ = G.run_ga(dict(K.CONFIG), None)
    train = time.perf_counter() - t0
    fitness(ind, None)
    return seed, hist, timed([row("ga", seed, "best_individual", fit, *fitness.last)], train), []


RUN = {"dqn": run_dqn, "ddpg": run_ddpg, "ga": run_ga}


def train(job):
    """job = (algorithm, seed, hyperparameters, episodes, output folder of the agents or None); a failing seed does not stop the others"""
    algo, seed, *rest = job
    try:
        return RUN[algo](seed, *rest) + (None,)
    except Exception:
        return seed, [], [], [], traceback.format_exc()


def save(out, name, rows):
    path = os.path.join(out, name + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("saved", path)


def repeat(algo, seeds, jobs, episodes, out):
    hp = None
    if algo != "ga":
        with open(os.path.join(HERE, "settings", algo + ".json")) as f:
            hp = json.load(f)["hyperparameters"]
    os.makedirs(out, exist_ok=True); t0 = time.time()
    curves, rows, saved, failed = {}, [], [], []
    with get_context("spawn").Pool(jobs) as pool:
        for seed, rewards, main, every, error in pool.imap_unordered(train, [(algo, s, hp, episodes, out) for s in seeds]):
            if error:
                print(f"seed {seed} FAILED\n{error}", flush=True); failed.append(dict(seed=seed, error=error)); continue
            curves[f"seed{seed}"] = np.array(rewards, float); rows += main; saved += every
            print(f"[{time.time() - t0:.0f} s] seed {seed}:", [(o["policy"], o["reward"], o["all_targets"]) for o in main], flush=True)
    rows.sort(key=lambda r: (r["policy"], r["seed"])); name = STEM[algo]
    if saved:
        save(out, name + "_saved_models", sorted(saved, key=lambda r: (r["seed"], r["agent_episode"], r["policy"])))
    if failed:
        save(out, name + "_failed", failed)
    if rows:
        save(out, name, rows); np.savez(os.path.join(out, name + "_curves.npz"), **curves)
    for kind in dict.fromkeys(r["policy"] for r in rows):
        q = [r for r in rows if r["policy"] == kind]; x = np.array([r["reward"] for r in q])
        sd = x.std(ddof=1) if len(x) > 1 else float("nan")
        print(f"{kind}: reward {x.mean():.2f} +/- {sd:.2f} (SD, n={len(x)}), all targets met in {sum(r['all_targets'] for r in q)}/{len(x)}")


def verify_row(job):
    file, r = job
    D = simulate_original(*([float(x) for x in r[k].split()] for k in ("time_s", "temp_C")))
    fast = [float(r[k]) for k in ("Dv10", "Dv50", "Dv90")]
    return dict(file=file, seed=r["seed"], policy=r["policy"], Dv10=round(D[0], 2), Dv50=round(D[1], 2), Dv90=round(D[2], 2),
                max_abs_diff_um=round(max(abs(x - y) for x, y in zip(D, fast)), 3), all_targets_original=int(sum(met(D)) == 3),
                all_targets_fast=int(r["all_targets"]))


def verify(jobs, out):
    """all reported temperature profiles with the original model"""
    todo = []
    for path in sorted(glob.glob(os.path.join(out, "*.csv"))):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and "policy" in rows[0] and "time_s" in rows[0]:
            todo += [(os.path.basename(path), r) for r in rows]
    with get_context("spawn").Pool(jobs) as pool:
        res = pool.map(verify_row, todo, chunksize=1)
    save(out, "verify_original_model", res)
    print(f"{len(res)} profiles, largest difference {max(r['max_abs_diff_um'] for r in res)} um, target decision differs in "
          f"{sum(r['all_targets_original'] != r['all_targets_fast'] for r in res)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Training of the DQN, DDPG and GA with several random seeds")
    ap.add_argument("mode", choices=["check", "dqn", "ddpg", "ga", "verify"])
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1, help="number of parallel processes")
    ap.add_argument("--episodes", type=int, default=EPISODES, help="training episodes (DQN, DDPG)")
    ap.add_argument("--out", default="runs", help="output folder")
    args = ap.parse_args()
    if args.mode == "check":
        check()
    elif args.mode == "verify":
        verify(args.jobs, args.out)
    else:
        repeat(args.mode, range(args.first_seed, args.first_seed + args.seeds), args.jobs, args.episodes, args.out)
