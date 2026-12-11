"""Algoritmo genético (DEAP) trabalhando para o modelo: etapa 3 do plano PSO -> PPO -> AG.

Parte da rede do fim do PPO (ppo_last.pt). Cada indivíduo tem:
  - 41 bits: 1 mantém o canal da observação, 0 descarta (seleção de características);
  - os pesos da última camada da rede, que sofrem mutação leve.

Aptidão = fração de pontos contra o `heuristic` - lambda * (canais usados / 41)

Desligar um canal é zerar os pesos que saem dele; por isso o agent.py não muda.

Uso (dentro desta pasta, com a .venv da arena):
    ../arena/.venv/bin/python ga.py

Entrega: checkpoints/4_ag/ga_best.pt, só se ganhar mais partidas que a rede do PPO.
"""
import copy
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from deap import base, creator, tools
from tqdm import tqdm

import ppo
from agent import N_CHANNELS, N_INPUT, N_SPATIAL, PolicyNet


CFG = {
    "ga": {
        "population_size": 24,
        "generations": 40,
        "games_per_individual": 16,
        "elite_size": 2,
        "tournament_size": 3,
        "crossover_rate": 0.9,
        "blx_alpha": 0.5,           # BLX: o filho pode passar um pouco dos pais
        "bit_mutation_rate": 0.02,  # chance de ligar/desligar cada canal
        "mutation_rate": 0.1,       # chance de cada peso mudar
        "mutation_std_start": 0.02, # a mutação dos pesos diminui ao longo das gerações
        "mutation_std_end": 0.005,
    },
    "lambda": 0.1,                  # peso da penalidade por canal usado
    "final_games": 120,             # partidas da comparação final com o PPO
    "final_seed": 3_000_000,        # seeds que não aparecem em nenhum treino
    "seed": 42,
}

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", np.ndarray, fitness=creator.FitnessMax)


# ---------- indivíduo <-> rede ----------

def split(individual):
    """Bits e pesos, como vistas do mesmo vetor (mudar a vista muda o indivíduo)."""
    array = np.asarray(individual)
    return array[:N_CHANNELS], array[N_CHANNELS:]


def to_net(individual, base_net):
    bits, weights = split(individual)
    net = copy.deepcopy(base_net)
    torch.nn.utils.vector_to_parameters(torch.tensor(weights, dtype=torch.float32), net.fc.parameters())
    off = torch.tensor(bits == 0)
    # os escalares são as últimas entradas da fc1; o papel (o último) fica sempre ligado
    first = net.fc1.in_features - (N_INPUT - N_SPATIAL)
    last = first + N_CHANNELS - N_SPATIAL
    with torch.no_grad():
        net.conv1.weight[:, off[:N_SPATIAL]] = 0.0
        net.fc1.weight[:, first:last][:, off[N_SPATIAL:]] = 0.0
    return net


# ---------- operadores (DEAP) ----------

def mate(a, b):
    bits_a, weights_a = split(a)
    bits_b, weights_b = split(b)
    tools.cxUniform(bits_a, bits_b, indpb=0.5)
    tools.cxBlend(weights_a, weights_b, alpha=CFG["ga"]["blx_alpha"])
    return a, b


def mutate(individual, std):
    bits, weights = split(individual)
    tools.mutFlipBit(bits, indpb=CFG["ga"]["bit_mutation_rate"])
    tools.mutGaussian(weights, mu=0.0, sigma=std, indpb=CFG["ga"]["mutation_rate"])
    return (individual,)


def clone(individual):
    new = creator.Individual(np.array(individual))
    if individual.fitness.valid:
        new.fitness.values = individual.fitness.values
    return new


# ---------- partidas ----------

def play(pool, nets, seeds):
    """Cada rede joga as mesmas seeds contra o heuristic: pontos e vitórias de cada uma."""
    jobs = []
    for net in nets:
        vector = ppo.net_to_vector(net)
        jobs += [(vector, seed, "heuristic", ppo.CFG["reward"], ppo.CFG["role"], False, None) for seed in seeds]
    results = pool.map(ppo.play_game, jobs, chunksize=1)
    points = np.array([r["points"] for r in results]).reshape(len(nets), len(seeds))
    wins = np.array([r["win"] for r in results]).reshape(len(nets), len(seeds))
    return points.mean(axis=1), wins.sum(axis=1)


def evaluate_population(pool, population, seeds, base_net):
    points, wins = play(pool, [to_net(ind, base_net) for ind in population], seeds)
    for ind, p in zip(population, points):
        bits, _ = split(ind)
        ind.fitness.values = (float(p - CFG["lambda"] * bits.sum() / N_CHANNELS),)
    return points, wins


def main():
    cfg = CFG["ga"]
    random.seed(CFG["seed"])            # o DEAP usa o random do Python
    rng = np.random.default_rng(CFG["seed"])
    save_dir = Path(ppo.CFG["save"]["dir"]) / "4_ag"
    save_dir.mkdir(parents=True, exist_ok=True)
    source = save_dir.parent / "3_ppo" / "ppo_last.pt"
    if not source.exists():
        raise SystemExit(f"{source} não existe: rode o ppo.py antes")

    ppo_net = PolicyNet()
    ppo_net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["model"])
    base_vector = np.concatenate([np.ones(N_CHANNELS), ppo.net_to_vector(ppo_net.fc).astype(np.float64)])

    toolbox = base.Toolbox()
    toolbox.register("individual", lambda: creator.Individual(base_vector))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("clone", clone)
    toolbox.register("select", tools.selTournament, tournsize=cfg["tournament_size"])
    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate)

    # população inicial: a rede do PPO intacta + cópias mutadas
    population = toolbox.population(n=cfg["population_size"])
    for individual in population[1:]:
        toolbox.mutate(individual, std=cfg["mutation_std_start"])

    history = []
    started = time.time()
    with Pool(ppo.CFG["run"]["workers"]) as pool:
        bar = tqdm(range(1, cfg["generations"] + 1), desc="AG")
        for generation in bar:
            t0 = time.time()
            # seeds novas a cada geração, iguais para todos: compara justo e não decora mapas
            seeds = [int(s) for s in rng.integers(1_000_000, 2_000_000, cfg["games_per_individual"])]
            points, wins = evaluate_population(pool, population, seeds, ppo_net)

            i = int(np.argmax([ind.fitness.values[0] for ind in population]))
            best = toolbox.clone(population[i])
            channels = int(split(best)[0].sum())
            history.append({
                "generation": generation,
                "best_fitness": best.fitness.values[0],
                "best_points": float(points[i]),
                "best_wins": int(wins[i]),
                "best_channels": channels,
                "mean_points": float(points.mean()),
                "seconds": time.time() - t0,
            })
            (save_dir / "ga_history.json").write_text(json.dumps(history, indent=2))
            print(f"geração {generation:3d} | aptidão {best.fitness.values[0]:.3f} "
                  f"| pontos {100 * points[i]:.1f}% (média {100 * points.mean():.1f}%) "
                  f"| vitórias {wins[i]}/{len(seeds)} | canais {channels}/{N_CHANNELS} "
                  f"| {time.time() - t0:.0f}s", flush=True)

            bar.set_postfix_str(f"melhor: {100 * points[i]:.1f}% dos pontos")

            # próxima geração: elite + filhos (torneio -> cruzamento -> mutação)
            progress = generation / cfg["generations"]
            std = cfg["mutation_std_start"] + progress * (cfg["mutation_std_end"] - cfg["mutation_std_start"])
            elite = [toolbox.clone(ind) for ind in tools.selBest(population, cfg["elite_size"])]
            children = [toolbox.clone(ind) for ind in
                        toolbox.select(population, cfg["population_size"] - cfg["elite_size"])]
            for a, b in zip(children[::2], children[1::2]):
                if random.random() < cfg["crossover_rate"]:
                    toolbox.mate(a, b)
            for child in children:
                toolbox.mutate(child, std=std)
            population = elite + children

        # comparação final, em partidas novas
        ga_net = to_net(best, ppo_net)
        seeds = [CFG["final_seed"] + k for k in range(CFG["final_games"])]
        points, wins = play(pool, [ppo_net, ga_net], seeds)

    print(f"tempo total: {(time.time() - started) / 60:.1f} min")
    print(f"PPO: {wins[0]}/{len(seeds)} vitórias, {100 * points[0]:.1f}% dos pontos")
    print(f"AG:  {wins[1]}/{len(seeds)} vitórias, {100 * points[1]:.1f}% dos pontos")
    # mais vitórias; no empate, mais pontos
    if (wins[1], points[1]) > (wins[0], points[0]):
        path = save_dir / "ga_best.pt"
        bits, _ = split(best)
        torch.save({"model": ga_net.state_dict(), "algorithm": "pso+ppo+ga",
                    "points": float(points[1]), "channels": [int(b) for b in bits]}, path)
        print(f"o AG melhorou: agente final salvo em {path}")
    else:
        print(f"o AG não melhorou: o agente final continua sendo {source}")


if __name__ == "__main__":
    main()
