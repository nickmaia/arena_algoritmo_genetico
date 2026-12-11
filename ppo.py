"""PPO para a arena TankGrid (etapa 2 do plano: PSO -> PPO -> AG).

A política é a `PolicyNet` do agent.py desta pasta; o crítico só existe no treino.
A cada atualização: joga algumas partidas inteiras em paralelo, calcula as
vantagens (GAE) e ajusta as redes com o PPO com clipping.
Os adversários são o bot `random`, o `heuristic` e a melhor versão dela mesma.
Também joga contra as 10 melhores redes do enxame (a liga).
Começa da rede vencedora do enxame (pso_winner.pt) ou da que imitou o professor.
Se já existe um ppo_best.pt, o treino continua a partir dos pesos dele.
Se já existe um pso_best.json, usa a configuração que o enxame escolheu.

Uso (dentro desta pasta, com a .venv da arena):
    ../arena/.venv/bin/python ppo.py

Assistir a melhor rede:
    ../arena/.venv/bin/python assistir.py --weights checkpoints/3_ppo/ppo_best.pt
"""
import copy
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# a rede vem do agent.py desta pasta; o motor vem da arena/, que não é alterada
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "arena"))
from agent import N_INPUT, N_SPATIAL, VIEW_SIZE, Agent, PolicyNet, RoleTracker  # noqa: E402
from tankgrid import TankGridConfig  # noqa: E402
from tankgrid.agents import PolicyBot  # noqa: E402
from tankgrid.env import TankGridEnv  # noqa: E402


MAX_STEPS = 800     # passos por partida, como no torneio

CFG = {
    "ppo": {
        "updates": 1000,
        "critic_warmup": 5,         # atualizações só do crítico, se a rede inicial veio sem ele
        "games_per_update": 12,     # partidas inteiras por atualização
        "epochs": 4,
        "batch_size": 1024,
        "learning_rate": 3e-4,      # cai linearmente até quase zero
        "critic_learning_rate": 1e-3,
        "gamma": 0.99,              # por passo do mundo
        "gae_lambda": 0.95,
        "clip": 0.2,
        "entropy_coef": 0.01,
        "grad_clip": 0.5,
        "target_kl": 0.03,          # para as épocas se a política mudou demais
    },
    "opponent": {
        # chance de cada adversário; vai de `start` até `end` ao longo do treino.
        # "self" é a melhor versão salva (ppo_best.pt); "league" são as 10 do enxame, em rodízio
        "start": {"random": 0.80, "heuristic": 0.10, "self": 0.05, "league": 0.05},
        "end": {"random": 0.05, "heuristic": 0.40, "self": 0.10, "league": 0.45},
    },
    "league": "2_pso/pso_top_*.pt",       # redes do enxame que viram rivais
    # rede inicial: a primeira que existir; senão, pesos aleatórios
    "start_from": ["2_pso/pso_winner.pt", "1_professor/imitacao.pt"],
    "resume": True,                 # continua do ppo_best.pt, se existir (já na mistura `end`)
    "reward": {                     # pesos da recompensa do ambiente (TankGridConfig)
        "reward_score": 0.02,
        "reward_win": 1.0,
        "reward_capture": 0.5,
        "reward_xp": 0.01,
        "reward_kill": 0.1,
        "reward_death": -0.1,
        "reward_approach": 0.0,     # trocada pela aproximação só dos tanques de torre
    },
    "role": {                       # recompensa extra de cada tanque, conforme o papel
        # 2 de torre: tomam e guardam as torres
        "tower_approach": 1.0,      # por chegar mais perto de uma torre que não é nossa
        "tower_near": 0.01,         # por passo a até 5 casas de uma torre
        # 1 vigia: protege os outros dois e farma
        "guard_near": 0.005,        # por passo a até 6 casas de um tanque de torre
        "guard_ally_death": -0.3,   # quando um tanque de torre morre
        "guard_xp": 0.02,           # por ponto de XP que o vigia ganha
    },
    "eval": {
        "every": 20,                # atualizações entre avaliações
        "games": 48,                # partidas contra cada adversário da avaliação
        "opponents": ["heuristic"],
        "first_seed": 2_000_000,    # as seeds do treino ficam abaixo de 1 milhão
    },
    "run": {
        "seed": 42,
        "workers": 6,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    },
    "save": {
        "dir": str(HERE / "checkpoints"),
        "name": "3_ppo/ppo",          # gera ppo_best.pt, ppo_last.pt e ppo_history.json
    },
}


# ---------- partida (roda nos processos paralelos) ----------

def snapshot(game):
    """O que é preciso lembrar de antes do passo do mundo."""
    return {
        "tanks": {t.id: (t.x, t.y, t.xp, t.deaths) for t in game.team_tanks(0)},
        "targets": [t.index for t in game.towers if t.owner != 0] or [t.index for t in game.towers],
    }


def role_reward(game, before, roles, tank_id, w):
    """Recompensa extra de um tanque pelo que fez no passo, conforme o papel dele."""
    tank = game.tanks[tank_id]
    x, y, xp, deaths = before["tanks"][tank_id]
    survived = tank.alive and tank.deaths == deaths
    reward = 0.0
    if roles[tank_id]:      # vigia
        reward += w["guard_xp"] * max(0.0, tank.xp - xp)
        for ally_id, ally_is_guard in roles.items():
            if not ally_is_guard and game.tanks[ally_id].deaths > before["tanks"][ally_id][3]:
                reward += w["guard_ally_death"]
        allies = [game.tanks[i] for i, is_guard in roles.items() if not is_guard]
        if survived and any(a.alive and max(abs(a.x - tank.x), abs(a.y - tank.y)) <= 6 for a in allies):
            reward += w["guard_near"]
    elif survived:          # torre
        dist_before = min(int(game.dist_to_tower[k][y, x]) for k in before["targets"])
        dist_after = min(int(game.dist_to_tower[k][tank.y, tank.x]) for k in before["targets"])
        reward += w["tower_approach"] * (dist_before - dist_after) / 40
        if min(int(d[tank.y, tank.x]) for d in game.dist_to_tower) <= 5:
            reward += w["tower_near"]
    return reward


def play_game(args):
    """Joga uma partida inteira e devolve o resultado e, no treino, os passos."""
    vector, seed, opponent, reward, role, keep_steps, best_path = args
    torch.set_num_threads(1)
    net = PolicyNet()
    torch.nn.utils.vector_to_parameters(torch.tensor(vector), net.parameters())
    net.eval()

    config = TankGridConfig(
        seed=seed,
        opponent="heuristic" if opponent in ("self", "league") else opponent,
        max_steps=MAX_STEPS,
        control="team",
        auto_upgrade=True,
        view_size=VIEW_SIZE,
        **reward,
    )
    # contra ela mesma ou a liga: o vermelho joga com os pesos de um checkpoint
    bot = PolicyBot(Agent(best_path), view_size=VIEW_SIZE) if opponent in ("self", "league") else None
    env = TankGridEnv(config=config, opponent=bot)
    obs, info = env.reset(seed=seed)
    tracker = RoleTracker()
    generator = torch.Generator().manual_seed(seed)
    spatial, scalars, actions, log_probs, rewards, tanks = [], [], [], [], [], []
    last_step = {}      # última decisão de cada tanque
    done = False
    with torch.no_grad():
        while not done:
            obs = tracker.add_role(obs)
            logits = net(torch.as_tensor(obs).unsqueeze(0)).squeeze(0)
            log_p = torch.log_softmax(logits, dim=-1)
            # amostra a ação, como o adaptador do torneio faz
            action = int(torch.multinomial(log_p.exp(), 1, generator=generator))
            if keep_steps:
                if tracker.turn == 0:   # começou um passo do mundo
                    before, roles = snapshot(env.game), {}
                tank_id = info["acting_tank"]
                roles[tank_id] = bool(obs[-1, 0, 0])
                last_step[tank_id] = len(actions)
                tanks.append(tank_id)
                rewards.append(0.0)
                # os escalares são planos constantes: basta guardar um ponto
                spatial.append(obs[:N_SPATIAL].astype(np.float16))
                scalars.append(obs[N_SPATIAL:, 0, 0].copy())
                actions.append(action)
                log_probs.append(float(log_p[action]))
            obs, reward_step, terminated, truncated, info = env.step(action)
            if keep_steps and info["events"] is not None:   # o mundo avançou
                # a recompensa do time vai para a última decisão de cada tanque
                for i in last_step.values():
                    rewards[i] += reward_step
                for tank_id in roles:
                    rewards[last_step[tank_id]] += role_reward(env.game, before, roles, tank_id, role)
            done = terminated or truncated
    env.close()

    blue, red = info["score"]
    result = {
        "opponent": opponent,
        "win": int(info["winner"] == 0),
        "points": blue / (blue + red) if blue + red > 0 else 0.5,  # fração de pontos
    }
    if keep_steps:
        result["spatial"] = np.stack(spatial)
        result["scalars"] = np.stack(scalars)
        result["actions"] = np.array(actions, dtype=np.int64)
        result["log_probs"] = np.array(log_probs, dtype=np.float32)
        result["rewards"] = np.array(rewards, dtype=np.float32)
        result["tanks"] = np.array(tanks)
    return result


# ---------- redes e vantagens ----------

class Critic(nn.Module):
    """Estima o retorno esperado a partir da observação."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(N_SPATIAL, 16, kernel_size=3, stride=2)  # 15x15 -> 7x7
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=2)         # 7x7 -> 3x3
        self.fc1 = nn.Linear(16 * 3 * 3 + N_INPUT - N_SPATIAL, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, spatial, scalars):
        x = torch.relu(self.conv1(spatial))
        x = torch.relu(self.conv2(x))
        x = torch.cat([x.flatten(1), scalars], dim=1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(1)


def build_obs(spatial, scalars):
    """Remonta a entrada (42, 15, 15) que a PolicyNet espera."""
    planes = scalars[:, :, None, None].expand(-1, -1, VIEW_SIZE, VIEW_SIZE)
    return torch.cat([spatial, planes], dim=1)


def net_to_vector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().cpu().numpy()


def compute_gae(rewards, values, gamma, gae_lambda):
    """Vantagens de um tanque na partida inteira (depois do último passo o valor é 0)."""
    advantages = np.zeros_like(rewards)
    last, next_value = 0.0, 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * gae_lambda * last
        advantages[t] = last
        next_value = values[t]
    return advantages


# ---------- uma atualização do PPO ----------

def update_networks(policy, critic, optimizer, games, cfg, device, warmup=False):
    spatial = torch.from_numpy(np.concatenate([g["spatial"] for g in games])).to(device)
    scalars = torch.from_numpy(np.concatenate([g["scalars"] for g in games])).to(device)
    actions = torch.from_numpy(np.concatenate([g["actions"] for g in games])).to(device)
    old_log_probs = torch.from_numpy(np.concatenate([g["log_probs"] for g in games])).to(device)
    n = len(actions)

    with torch.no_grad():
        values = torch.cat([critic(spatial[i:i + 4096].float(), scalars[i:i + 4096])
                            for i in range(0, n, 4096)]).cpu().numpy()

    # as vantagens são calculadas por partida e por tanque
    advantages, start = [], 0
    for g in games:
        end = start + len(g["rewards"])
        game_values, game_advantages = values[start:end], np.zeros(end - start, dtype=np.float32)
        for tank_id in np.unique(g["tanks"]):
            mine = g["tanks"] == tank_id
            game_advantages[mine] = compute_gae(g["rewards"][mine], game_values[mine],
                                                cfg["gamma"], cfg["gae_lambda"])
        advantages.append(game_advantages)
        start = end
    advantages = np.concatenate(advantages)
    returns = torch.from_numpy(advantages + values).to(device)
    advantages = torch.from_numpy(advantages).to(device)

    entropies, kls = [], []
    for epoch in range(cfg["epochs"]):
        order = torch.randperm(n, device=device)
        epoch_kls = []
        for i in range(0, n, cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            sp, sc = spatial[idx].float(), scalars[idx]

            dist = torch.distributions.Categorical(logits=policy(build_obs(sp, sc)))
            log_ratio = dist.log_prob(actions[idx]) - old_log_probs[idx]
            ratio = log_ratio.exp()

            adv = advantages[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            clipped = torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"])
            policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
            value_loss = 0.5 * ((critic(sp, sc) - returns[idx]) ** 2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + value_loss - cfg["entropy_coef"] * entropy
            if warmup:      # só o crítico aprende, para não estragar a rede inicial
                loss = value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
            nn.utils.clip_grad_norm_(critic.parameters(), cfg["grad_clip"])
            optimizer.step()

            entropies.append(entropy.item())
            epoch_kls.append(((ratio - 1) - log_ratio).mean().item())
        kls.append(float(np.mean(epoch_kls)))
        if kls[-1] > cfg["target_kl"]:
            break
    return float(np.mean(entropies)), kls[-1]


def evaluate(pool, policy, cfg):
    """Joga sempre as mesmas partidas de avaliação: fração de pontos e vitórias."""
    ev = cfg["eval"]
    vector = net_to_vector(policy)
    jobs = [(vector, ev["first_seed"] + i, opponent, cfg["reward"], cfg["role"], False, None)
            for opponent in ev["opponents"] for i in range(ev["games"])]
    results = pool.map(play_game, jobs, chunksize=1)
    return float(np.mean([r["points"] for r in results])), int(sum(r["win"] for r in results))


def save_checkpoint(path, policy, critic, update, points, cfg):
    payload = {
        "model": policy.state_dict(),   # formato que o agent.py e o play.py leem
        "critic": critic.state_dict(),  # só para continuar o treino
        "algorithm": "ppo",
        "update": update,
        "points": points,
        "cfg": cfg,
    }
    torch.save(payload, path)


# ---------- treino ----------

def load_pso_config(cfg):
    """Aplica a configuração escolhida pelo enxame (pso.py), se existir."""
    cfg = copy.deepcopy(cfg)
    path = Path(cfg["save"]["dir"]) / "2_pso" / "pso_best.json"
    if path.exists():
        best = json.loads(path.read_text())
        cfg["ppo"].update(best["ppo"])
        cfg["reward"].update(best["reward"])
        cfg["role"].update(best["role"])
        print(f"configuração do enxame: {best['ppo']} {best['reward']} {best['role']}")
    else:
        print("sem pso_best.json: usando a configuração do CFG")
    return cfg


def train(cfg, pool, verbose=True):
    """Treina e devolve a melhor fração de pontos na avaliação (nota para o PSO)."""
    ppo, run, ev = cfg["ppo"], cfg["run"], cfg["eval"]
    eval_games = ev["games"] * len(ev["opponents"])
    log = print if verbose else (lambda *args, **kwargs: None)
    save_dir = Path(cfg["save"]["dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    name = cfg["save"]["name"]
    best_path = save_dir / f"{name}_best.pt"
    best_path.parent.mkdir(exist_ok=True)
    history_path = save_dir / f"{name}_history.json"
    resume = cfg["resume"] and best_path.exists()
    history = json.loads(history_path.read_text()) if resume and history_path.exists() else []
    first_update = history[-1]["update"] if history else 0
    # continuando, a seed muda para não repetir as mesmas partidas
    rng = np.random.default_rng(run["seed"] + first_update)
    torch.manual_seed(run["seed"] + first_update)
    started = time.time()

    device = torch.device(run["device"])
    policy, critic = PolicyNet().to(device), Critic().to(device)
    start_path = best_path
    if not resume:
        start_path = next((save_dir / n for n in cfg["start_from"] if (save_dir / n).exists()), None)
    league = sorted(save_dir.glob(cfg["league"])) if cfg["league"] else []
    league_turn = 0
    log(f"rivais na liga: {len(league)}")
    warmup = 0
    if start_path is not None:
        checkpoint = torch.load(start_path, map_location=device, weights_only=True)
        policy.load_state_dict(checkpoint["model"])
        if "critic" in checkpoint:
            critic.load_state_dict(checkpoint["critic"])
        else:
            warmup = ppo["critic_warmup"]
        log(f"continuando de {start_path}")
    else:
        log("começando com pesos aleatórios")
    optimizer = torch.optim.Adam([
        {"params": policy.parameters(), "lr": ppo["learning_rate"]},
        {"params": critic.parameters(), "lr": ppo["critic_learning_rate"]},
    ], eps=1e-5)
    base_lrs = [ppo["learning_rate"], ppo["critic_learning_rate"]]

    # nota inicial: um checkpoint novo só substitui o melhor se não for pior que ela
    best_points, wins = evaluate(pool, policy, cfg)
    log(f"no início: pontos {100 * best_points:.1f}% | vitórias {wins}/{eval_games}", flush=True)
    if not resume:
        save_checkpoint(best_path, policy, critic, 0, best_points, cfg)

    bar = tqdm(range(1, ppo["updates"] + 1), desc="PPO", disable=not verbose)
    for step in bar:
        t0 = time.time()
        update = first_update + step
        progress = (step - 1) / ppo["updates"]
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * (1 - progress)

        # 1) joga
        names = list(cfg["opponent"]["end"])
        start = np.array([cfg["opponent"]["start"][n] for n in names])
        end = np.array([cfg["opponent"]["end"][n] for n in names])
        mix = end if resume else start + (end - start) * progress
        vector = net_to_vector(policy)
        jobs = []
        for _ in range(ppo["games_per_update"]):
            opponent = str(rng.choice(names, p=mix / mix.sum()))
            seed = int(rng.integers(0, 1_000_000))
            rival = best_path
            if opponent == "league" and league:
                rival = league[league_turn % len(league)]   # uma por partida, sem pular nenhuma
                league_turn += 1
            jobs.append((vector, seed, opponent, cfg["reward"], cfg["role"], True, str(rival)))
        games = pool.map(play_game, jobs, chunksize=1)

        # 2) aprende
        entropy, kl = update_networks(policy, critic, optimizer, games, ppo, device,
                                      warmup=step <= warmup)

        record = {
            "update": update,
            "opponents": {n: sum(g["opponent"] == n for g in games) for n in names},
            "train_wins": {n: sum(g["win"] for g in games if g["opponent"] == n) for n in names},
            "reward": float(np.mean([g["rewards"].sum() for g in games])),
            "entropy": entropy,
            "kl": kl,
        }
        duels = " ".join(f"{n} {record['train_wins'][n]}/{record['opponents'][n]}" for n in names)
        line = (f"atualização {update:4d} | vitórias: {duels} "
                f"| recompensa {record['reward']:7.2f} | entropia {entropy:.2f} | kl {kl:.4f}")

        # 3) avalia sempre nas mesmas seeds, contra o heuristic
        if step % ev["every"] == 0 or step == ppo["updates"]:
            record["points"], record["wins"] = evaluate(pool, policy, cfg)
            line += f" || pontos {100 * record['points']:.1f}% | vitórias {record['wins']}/{eval_games}"
            save_checkpoint(save_dir / f"{name}_last.pt", policy, critic, update, record["points"], cfg)
            if record["points"] >= best_points:
                best_points = record["points"]
                save_checkpoint(best_path, policy, critic, update, best_points, cfg)
                line += " *"

        bar.set_postfix_str(f"melhor: {100 * best_points:.1f}% dos pontos")
        record["seconds"] = time.time() - t0
        history.append(record)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)
        log(f"{line} | {record['seconds']:.1f}s", flush=True)

    log(f"tempo total: {(time.time() - started) / 60:.1f} min | melhor: {100 * best_points:.1f}% dos pontos")
    return best_points


if __name__ == "__main__":
    # os processos são criados antes de usar a GPU
    with Pool(CFG["run"]["workers"]) as pool:
        train(load_pso_config(CFG), pool)
