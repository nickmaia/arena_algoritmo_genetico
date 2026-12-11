"""Tunagem de hiperparâmetros por enxame de partículas (PSO, com DEAP): etapa 1 do plano PSO -> PPO -> AG.

Cada partícula é uma configuração do PPO. Para dar a nota, o PPO faz um treino
curto com ela e joga contra o `random` e o `heuristic`: a nota é a fração média
de pontos. O `random` entra na nota porque um treino curto quase não pontua
contra o `heuristic`, e o enxame ficaria sem direção.

Uso (dentro desta pasta, com a .venv da arena):
    ../arena/.venv/bin/python pso.py

Cada partícula segue uma das 5 melhores (que não seja ela mesma). No fim, as 5
melhores redes continuam treinando por mais tempo, e fica a vencedora.

Entrega, em checkpoints/2_pso/ (o ppo.py lê tudo sozinho):
    pso_best.json              configuração vencedora
    pso_winner.pt              rede vencedora, de onde o PPO começa
    pso_top_01.pt ... _10.pt   as 10 melhores redes, rivais no treino do PPO
"""
import copy
import json
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from deap import base, creator, tools
from tqdm import tqdm

import ppo


CFG = {
    "pso": {
        "particles": 10,
        "iterations": 5,
        "top": 5,               # quantas das melhores puxam as outras e vão para a final
        "league": 10,           # quantas redes ficam guardadas como rivais do PPO
        "w": 0.7,               # inércia
        "c1": 1.5,              # cognitivo (pbest)
        "c2": 1.5,              # social (uma das 5 melhores): w > (c1 + c2)/2 - 1, então converge
        "v_max": 0.2,           # velocidade máxima (cada variável vai de 0 a 1)
    },
    "training": {               # treino curto de cada partícula
        "updates": 40,
        "games": 12,            # partidas de avaliação contra cada bot
        "mix": {"random": 0.5, "heuristic": 0.4, "self": 0.1},
    },
    "final": {                  # treino mais longo das 5 melhores
        "updates": 150,
        "games": 30,
    },
    # o que o enxame procura: (grupo, nome, mínimo, máximo, escala)
    # "log": busca em log10; "log_gamma": busca em log10(1 - gamma); "int": número inteiro
    "space": [
        ("ppo", "learning_rate", 1e-4, 2e-3, "log"),
        ("ppo", "entropy_coef", 1e-3, 5e-2, "log"),
        ("ppo", "gamma", 0.98, 0.998, "log_gamma"),
        ("ppo", "gae_lambda", 0.90, 0.98, "linear"),
        ("ppo", "clip", 0.1, 0.3, "linear"),
        ("reward", "reward_xp", 0.0, 0.05, "linear"),
        ("reward", "reward_kill", 0.0, 0.5, "linear"),
        # recompensa de cada papel; nunca chega a zero, para os papéis não sumirem
        ("role", "tower_near", 0.005, 0.03, "linear"),
        ("role", "guard_xp", 0.01, 0.05, "linear"),
    ],
    "seed": 42,
}

SCALES = {
    "linear": (lambda v: v, float),
    "log": (np.log10, lambda u: float(10 ** u)),
    "log_gamma": (lambda v: np.log10(1 - v), lambda u: float(1 - 10 ** u)),
    "int": (lambda v: v, lambda u: int(round(u))),
    "int_log": (np.log10, lambda u: int(round(10 ** u))),
}

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Particle", np.ndarray, fitness=creator.FitnessMax, speed=None, best=None)


# ---------- partícula (0 a 1) <-> configuração do PPO ----------

def to_config(particle):
    config = {"ppo": {}, "reward": {}, "role": {}}
    for u, (group, name, low, high, scale) in zip(np.asarray(particle), CFG["space"]):
        go, back = SCALES[scale]
        config[group][name] = back(go(low) + u * (go(high) - go(low)))
    return config


def default_position():
    """A configuração padrão do ppo.py, para o enxame começar com ela também."""
    position = []
    for group, name, low, high, scale in CFG["space"]:
        go, _ = SCALES[scale]
        position.append((go(ppo.CFG[group][name]) - go(low)) / (go(high) - go(low)))
    return np.clip(position, 0, 1)


# ---------- nota ----------

def score(particle, pool, updates, games, start_from=None):
    config = to_config(particle)
    cfg = copy.deepcopy(ppo.CFG)
    cfg["ppo"].update(config["ppo"])
    cfg["reward"].update(config["reward"])
    cfg["role"].update(config["role"])
    cfg["ppo"]["updates"] = updates
    cfg["opponent"] = {"start": CFG["training"]["mix"], "end": CFG["training"]["mix"]}
    cfg["eval"].update(every=updates, games=games,
                       opponents=["random", "heuristic"])
    cfg["resume"] = False           # no enxame, todas partem da mesma rede inicial
    # na final, cada uma continua da própria rede
    cfg["start_from"] = [start_from or "1_professor/imitacao.pt"]
    cfg["league"] = None
    cfg["save"]["name"] = "2_pso/pso_temp"
    return ppo.train(cfg, pool, verbose=False)


# ---------- movimento ----------

def move(particle, leader, rng):
    c = CFG["pso"]
    x, pbest, g = np.asarray(particle), np.asarray(particle.best), np.asarray(leader)
    r1, r2 = rng.random(len(x)), rng.random(len(x))
    speed = c["w"] * particle.speed + c["c1"] * r1 * (pbest - x) + c["c2"] * r2 * (g - x)
    particle.speed = np.clip(speed, -c["v_max"], c["v_max"])
    particle[:] = np.clip(x + particle.speed, 0, 1)


def copy_particle(particle):
    new = creator.Particle(np.asarray(particle))
    new.fitness.values = particle.fitness.values
    return new


def choose_leader(particle, swarm, rng):
    """Sorteia o pbest de uma das 5 melhores, sem contar a própria partícula."""
    others = [p.best for p in swarm if p is not particle]
    leaders = tools.selBest(others, CFG["pso"]["top"])
    return leaders[rng.integers(len(leaders))]


def keep_network(archive, particle, path, save_dir):
    """Guarda a rede que a partícula treinou, se estiver entre as melhores."""
    shutil.copy(save_dir / "pso_temp_best.pt", path)
    archive.append((particle.fitness.values[0], copy_particle(particle), path))
    archive.sort(key=lambda item: item[0], reverse=True)
    for _, _, worse in archive[CFG["pso"]["league"]:]:
        worse.unlink()
    del archive[CFG["pso"]["league"]:]


def main():
    rng = np.random.default_rng(CFG["seed"])
    save_dir = Path(ppo.CFG["save"]["dir"]) / "2_pso"
    save_dir.mkdir(parents=True, exist_ok=True)
    n_dims = len(CFG["space"])

    toolbox = base.Toolbox()
    toolbox.register("particle", lambda: creator.Particle(rng.random(n_dims)))
    toolbox.register("swarm", tools.initRepeat, list, toolbox.particle)
    toolbox.register("move", move, rng=rng)

    swarm = toolbox.swarm(n=CFG["pso"]["particles"])
    swarm[0][:] = default_position()
    for particle in swarm:
        particle.speed = np.zeros(n_dims)

    gbest, history, archive = None, [], []
    started = time.time()

    with Pool(ppo.CFG["run"]["workers"]) as pool:
        toolbox.register("evaluate", score, pool=pool, updates=CFG["training"]["updates"],
                         games=CFG["training"]["games"])
        bar = tqdm(total=CFG["pso"]["iterations"] * len(swarm), desc="PSO")
        for iteration in range(1, CFG["pso"]["iterations"] + 1):
            for i, particle in enumerate(swarm):
                t0 = time.time()
                particle.fitness.values = (toolbox.evaluate(particle),)
                if particle.best is None or particle.fitness > particle.best.fitness:
                    particle.best = copy_particle(particle)
                keep_network(archive, particle, save_dir / f"pso_net_{iteration}_{i}.pt", save_dir)
                is_best = gbest is None or particle.fitness > gbest.fitness
                if is_best:
                    gbest = copy_particle(particle)
                    best = {"points": gbest.fitness.values[0], **to_config(gbest)}
                    (save_dir / "pso_best.json").write_text(json.dumps(best, indent=2))
                points, config = particle.fitness.values[0], to_config(particle)
                history.append({"iteration": iteration, "particle": i, "points": points, **config})
                (save_dir / "pso_history.json").write_text(json.dumps(history, indent=2))
                values = " ".join(f"{k}={v:.4g}" for g in config.values() for k, v in g.items())
                print(f"iteração {iteration} | partícula {i} | nota {100 * points:5.1f}% | {values} "
                      f"| {time.time() - t0:.0f}s{' *' if is_best else ''}", flush=True)
                bar.set_postfix_str(f"melhor nota: {100 * gbest.fitness.values[0]:.1f}%")
                bar.update()
            for particle in swarm:
                toolbox.move(particle, choose_leader(particle, swarm, rng))

        # as 10 melhores redes viram os rivais do PPO
        for old in save_dir.glob("pso_top_*.pt"):
            old.unlink()
        for k, (_, _, path) in enumerate(archive, start=1):
            path.rename(save_dir / f"pso_top_{k:02d}.pt")

        # final: as 5 melhores continuam treinando, e a vencedora fica
        finalists = archive[:CFG["pso"]["top"]]
        print(f"final: treino mais longo das {len(finalists)} melhores", flush=True)
        final = []
        bar.close()
        for k, (_, particle, _) in enumerate(tqdm(finalists, desc="PSO, final"), start=1):
            points = score(particle, pool, CFG["final"]["updates"], CFG["final"]["games"],
                           start_from=f"2_pso/pso_top_{k:02d}.pt")
            if not final or points > max(f["points"] for f in final):
                shutil.copy(save_dir / "pso_temp_best.pt", save_dir / "pso_winner.pt")
            # com poucas configurações, as redes da final completam as 10 rivais
            if len(archive) + k <= CFG["pso"]["league"]:
                shutil.copy(save_dir / "pso_temp_best.pt", save_dir / f"pso_top_{len(archive) + k:02d}.pt")
            final.append({"points": points, **to_config(particle)})
            print(f"finalista {k} | nota {100 * points:5.1f}%", flush=True)
        # em empate, fica a primeira, a mesma do pso_winner.pt
        final.sort(key=lambda f: f["points"], reverse=True)
        (save_dir / "pso_top5.json").write_text(json.dumps(final, indent=2))
        (save_dir / "pso_best.json").write_text(json.dumps(final[0], indent=2))

    for path in save_dir.glob("pso_temp_*"):    # redes dos treinos curtos
        path.unlink()
    print(f"tempo total: {(time.time() - started) / 60:.1f} min | nota da vencedora: "
          f"{100 * final[0]['points']:.1f}%")
    print(f"configuração vencedora salva em {save_dir / 'pso_best.json'}: {final[0]}")


if __name__ == "__main__":
    main()
