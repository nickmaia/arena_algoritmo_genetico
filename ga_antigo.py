"""Algoritmo genético para a arena TankGrid (fase 1: só AG, sem gradiente).

Cada indivíduo é o vetor de pesos da CNN pequena do `agent.py` desta pasta
(~9,7 mil pesos). A aptidão é a média de algumas partidas contra o bot,
somando placar, vitória, XP, torres capturadas e mortes, para separar
indivíduos que perdem de jeitos diferentes.
Começa contra o bot `random` e passa ao `heuristic` numa geração fixa.

Uso (dentro desta pasta, com a .venv da arena):
    python ga.py

Assistir o melhor indivíduo:
    python assistir.py
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

# a rede vem do agent.py desta pasta; o motor vem da arena/, que não é alterada
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "arena"))
from agent import PolicyNet  # noqa: E402
from tankgrid import TankGridConfig  # noqa: E402
from tankgrid.env import TankGridEnv  # noqa: E402


CFG = {
    "env": {
        "first_opponent": "random",     # bot das primeiras gerações
        "opponent": "heuristic",        # bot depois da troca
        "switch_generation": 101,        # geração em que troca para o heuristic
        "max_steps": 800,
    },
    "fitness": {
        "win_bonus": 500.0,     # soma por vitória, subtrai por derrota
        "score": 1.0,           # peso de (placar azul - placar vermelho)
        "xp": 1.0,              # peso do XP ganho pelo time
        "captures": 20.0,       # por torre capturada
        "deaths": -5.0,         # por tanque nosso abatido
    },
    "ga": {
        "population_size": 30,
        "generations": 300,
        "games_per_individual": 3,  # partidas para medir a aptidão
        "elite_size": 2,            # melhores copiados sem mudança
        "tournament_size": 3,
        "crossover_rate": 0.9,
        "mutation_rate": 0.1,       # chance de cada peso sofrer mutação
        "mutation_std": 0.05,       # desvio do ruído gaussiano
    },
    "resume": {
        "enabled": True,            # True: começa do último checkpoints/policy.pt
        "mutation_rate": 0.5,       # mutação maior só na população inicial,
        "mutation_std": 0.1,        # para as cópias do melhor não nascerem iguais
    },
    "run": {
        "seed": 42,
        "workers": 4,               # processos avaliando em paralelo
    },
    "save": {
        "dir": "checkpoints",
    },
}


# ---------- conversão vetor <-> rede ----------

def vector_to_net(vector):
    net = PolicyNet()
    torch.nn.utils.vector_to_parameters(torch.tensor(vector, dtype=torch.float32), net.parameters())
    net.eval()
    return net


def random_individual():
    # mesma inicialização que o PyTorch usa no nn.Linear
    net = PolicyNet()
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().copy()


# ---------- aptidão ----------

def play_game(net, seed, opponent, max_steps):
    """Joga uma partida e devolve o `info` do último passo."""
    config = TankGridConfig(
        seed=seed,
        opponent=opponent,
        max_steps=max_steps,
        control="team",
        auto_upgrade=True,
        view_size=15,
    )
    env = TankGridEnv(config=config)
    obs, _ = env.reset(seed=seed)
    generator = torch.Generator().manual_seed(seed)
    done = False
    with torch.no_grad():
        while not done:
            logits = net(torch.as_tensor(obs).unsqueeze(0)).squeeze(0)
            # amostra a ação, como o adaptador do torneio faz
            action = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)
            obs, _, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated
    env.close()
    return info


def game_fitness(info, w):
    """Aptidão de uma partida, com os pesos de CFG["fitness"]."""
    totals = info["totals"]  # acumulado do time azul na partida
    fitness = w["score"] * (info["score"][0] - info["score"][1])
    fitness += w["xp"] * totals["xp"]
    fitness += w["captures"] * totals["captures"]
    fitness += w["deaths"] * totals["deaths"]
    if info["winner"] == 0:
        fitness += w["win_bonus"]
    elif info["winner"] == 1:
        fitness -= w["win_bonus"]
    return fitness


def evaluate(args):
    """Aptidão de um indivíduo: média das partidas; devolve também as vitórias."""
    vector, seeds, opponent, max_steps, weights = args
    torch.set_num_threads(1)
    net = vector_to_net(vector)
    fitnesses, wins = [], 0
    for seed in seeds:
        info = play_game(net, seed, opponent, max_steps)
        fitnesses.append(game_fitness(info, weights))
        wins += int(info["winner"] == 0)
    return float(np.mean(fitnesses)), wins


# ---------- operadores genéticos ----------

def tournament(population, fitness, size, rng):
    chosen = rng.choice(len(population), size=size, replace=False)
    best = chosen[np.argmax(fitness[chosen])]
    return population[best]


def crossover(parent_a, parent_b, rng):
    # uniforme: cada peso vem de um dos dois pais
    mask = rng.random(parent_a.shape) < 0.5
    return np.where(mask, parent_a, parent_b)


def mutate(vector, rate, std, rng):
    mask = rng.random(vector.shape) < rate
    return vector + mask * rng.normal(0.0, std, vector.shape)


def save_individual(path, vector, generation, fitness):
    net = vector_to_net(vector)
    payload = {
        "model": net.state_dict(),   # formato que o agent.py e o play.py leem
        "algorithm": "genetic",
        "generation": generation,
        "fitness": fitness,
        "cfg": CFG,
    }
    torch.save(payload, path)


# ---------- laço principal ----------

def main():
    cfg_ga = CFG["ga"]
    rng = np.random.default_rng(CFG["run"]["seed"])
    torch.manual_seed(CFG["run"]["seed"])
    save_dir = Path(__file__).resolve().parent / CFG["save"]["dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = save_dir / "policy.pt"
    cfg_resume = CFG["resume"]
    if cfg_resume["enabled"] and checkpoint.exists():
        # continua do melhor anterior: 1 cópia exata + cópias mutadas
        net = PolicyNet()
        net.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
        best = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().copy()
        population = [best.copy()]
        while len(population) < cfg_ga["population_size"]:
            population.append(mutate(best, cfg_resume["mutation_rate"], cfg_resume["mutation_std"], rng))
        print(f"continuando de {checkpoint}")
    else:
        population = [random_individual() for _ in range(cfg_ga["population_size"])]
        print("começando com pesos aleatórios")
    history = []
    started = time.time()

    with Pool(CFG["run"]["workers"]) as pool:
        for generation in range(1, cfg_ga["generations"] + 1):
            t0 = time.time()
            # todos jogam as mesmas partidas na geração (comparação justa);
            # as seeds mudam a cada geração para não decorar mapas
            seeds = [int(s) for s in rng.integers(0, 1_000_000, cfg_ga["games_per_individual"])]
            cfg_env = CFG["env"]
            if generation < cfg_env["switch_generation"]:
                opponent = cfg_env["first_opponent"]
            else:
                opponent = cfg_env["opponent"]
            jobs = [(ind, seeds, opponent, cfg_env["max_steps"], CFG["fitness"]) for ind in population]
            results = pool.map(evaluate, jobs)
            fitness = np.array([r[0] for r in results])
            wins = np.array([r[1] for r in results])

            order = np.argsort(fitness)[::-1]
            best = order[0]
            save_individual(save_dir / "policy.pt", population[best], generation, float(fitness[best]))

            record = {
                "generation": generation,
                "opponent": opponent,
                "best_fitness": float(fitness[best]),
                "mean_fitness": float(fitness.mean()),
                "best_wins": int(wins[best]),
                "win_rate": float(wins.sum() / (len(population) * len(seeds))),
                "seconds": time.time() - t0,
            }
            history.append(record)
            with open(save_dir / "history.json", "w") as f:
                json.dump(history, f, indent=2)
            print(f"geração {generation:3d} ({opponent}) | melhor {record['best_fitness']:8.1f} "
                  f"| média {record['mean_fitness']:8.1f} "
                  f"| vitórias do melhor {record['best_wins']}/{len(seeds)} "
                  f"| vitórias pop {100 * record['win_rate']:5.1f}% "
                  f"| {record['seconds']:.0f}s")

            # próxima geração: elite + filhos (torneio -> cruzamento -> mutação)
            new_population = [population[i].copy() for i in order[:cfg_ga["elite_size"]]]
            while len(new_population) < cfg_ga["population_size"]:
                parent_a = tournament(population, fitness, cfg_ga["tournament_size"], rng)
                parent_b = tournament(population, fitness, cfg_ga["tournament_size"], rng)
                if rng.random() < cfg_ga["crossover_rate"]:
                    child = crossover(parent_a, parent_b, rng)
                else:
                    child = parent_a.copy()
                child = mutate(child, cfg_ga["mutation_rate"], cfg_ga["mutation_std"], rng)
                new_population.append(child)
            population = new_population

    print(f"tempo total: {(time.time() - started) / 60:.1f} min")
    print(f"melhor da última geração salvo em {save_dir / 'policy.pt'}")


if __name__ == "__main__":
    main()
