"""Imitação: a rede aprende a copiar o professor (professor.py), antes do PSO e do PPO.

Em cada rodada jogam-se algumas partidas, o professor diz o que faria em cada
decisão, e a rede treina (na GPU) para escolher a mesma ação. No começo quem joga
é o professor; aos poucos a própria rede joga e ele só corrige (DAgger), para ela
aprender a sair das situações em que ela mesma se mete.

Uso (dentro desta pasta, com a .venv da arena):
    ../arena/.venv/bin/python imitar.py

Entrega: checkpoints/1_professor/imitacao.pt
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import ppo
from agent import N_SPATIAL, VIEW_SIZE, PolicyNet, RoleTracker
from professor import RoleBot
from tankgrid import TankGridConfig
from tankgrid.env import TankGridEnv
from tankgrid.observations import encode_action


CFG = {
    "rounds": 80,
    "games_per_round": 12,
    "epochs": 3,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "student_full": 0.5,        # fração do treino a partir da qual só a rede joga
    "opponents": {"heuristic": 0.6, "professor": 0.3, "random": 0.1},
    "eval_every": 10,
    "seed": 42,
}


def collect(args):
    """Joga uma partida e anota a ação do professor em cada decisão."""
    vector, seed, opponent, student_prob = args
    torch.set_num_threads(1)
    net = PolicyNet()
    torch.nn.utils.vector_to_parameters(torch.tensor(vector), net.parameters())
    net.eval()
    rng = np.random.default_rng(seed)
    teacher = RoleBot(seed=seed, noise=0.0)

    config = TankGridConfig(seed=seed, max_steps=ppo.MAX_STEPS, control="team", auto_upgrade=True, view_size=VIEW_SIZE,
                            opponent="heuristic" if opponent == "professor" else opponent)
    env = TankGridEnv(config=config, opponent=RoleBot(seed=seed + 1) if opponent == "professor" else None)
    obs, info = env.reset(seed=seed)
    tracker = RoleTracker()
    spatial, scalars, labels = [], [], []
    done = False
    with torch.no_grad():
        while not done:
            obs = tracker.add_role(obs)
            tank = env.game.tanks[info["acting_tank"]]
            move, shoot, _ = teacher.act(env.game, tank)
            label = encode_action(move, shoot, tank.team)
            spatial.append(obs[:N_SPATIAL].astype(np.float16))
            scalars.append(obs[N_SPATIAL:, 0, 0].copy())
            labels.append(label)
            action = label
            if rng.random() < student_prob:
                probs = torch.softmax(net(torch.as_tensor(obs).unsqueeze(0)).squeeze(0), dim=-1).numpy()
                action = int(rng.choice(len(probs), p=probs / probs.sum()))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    env.close()
    return np.stack(spatial), np.stack(scalars), np.array(labels, dtype=np.int64)


def main():
    save_dir = Path(ppo.CFG["save"]["dir"]) / "1_professor"
    save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    names, chances = list(CFG["opponents"]), list(CFG["opponents"].values())
    history, best_points = [], -1.0
    started = time.time()

    # os processos são criados antes de usar a GPU
    with Pool(ppo.CFG["run"]["workers"]) as pool:
        device = torch.device(ppo.CFG["run"]["device"])
        net = PolicyNet().to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CFG["rounds"], eta_min=1e-5)

        bar = tqdm(range(1, CFG["rounds"] + 1), desc="Imitação")
        for step in bar:
            t0 = time.time()
            student_prob = min(1.0, (step - 1) / (CFG["student_full"] * CFG["rounds"]))
            vector = ppo.net_to_vector(net)
            jobs = [(vector, int(rng.integers(0, 1_000_000)), str(rng.choice(names, p=chances)), student_prob)
                    for _ in range(CFG["games_per_round"])]
            data = pool.map(collect, jobs, chunksize=1)
            spatial = torch.from_numpy(np.concatenate([d[0] for d in data])).to(device)
            scalars = torch.from_numpy(np.concatenate([d[1] for d in data])).to(device)
            labels = torch.from_numpy(np.concatenate([d[2] for d in data])).to(device)

            losses, hits = [], []
            for epoch in range(CFG["epochs"]):
                order = torch.randperm(len(labels), device=device)
                for i in range(0, len(order), CFG["batch_size"]):
                    idx = order[i:i + CFG["batch_size"]]
                    logits = net(ppo.build_obs(spatial[idx].float(), scalars[idx]))
                    loss = nn.functional.cross_entropy(logits, labels[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), CFG["grad_clip"])
                    optimizer.step()
                    losses.append(loss.item())
                    if epoch == 0:      # antes de rever os mesmos dados
                        hits.append((logits.argmax(1) == labels[idx]).float().mean().item())
            scheduler.step()

            record = {"round": step, "loss": float(np.mean(losses)), "accuracy": float(np.mean(hits)),
                      "student_prob": student_prob}
            line = (f"imitação {step:3d}/{CFG['rounds']} | perda {record['loss']:.3f} "
                    f"| ações iguais {100 * record['accuracy']:.1f}%")
            if step % CFG["eval_every"] == 0 or step == CFG["rounds"]:
                record["points"], record["wins"] = ppo.evaluate(pool, net, ppo.CFG)
                line += f" || pontos {100 * record['points']:.1f}% | vitórias {record['wins']}/{ppo.CFG['eval']['games']}"
                if record["points"] >= best_points:
                    best_points = record["points"]
                    torch.save({"model": net.state_dict(), "algorithm": "imitation",
                                "points": best_points}, save_dir / "imitacao.pt")
                    line += " *"
            bar.set_postfix_str(f"ações iguais: {100 * record['accuracy']:.1f}%")
            history.append(record)
            (save_dir / "imitacao_history.json").write_text(json.dumps(history, indent=2))
            print(f"{line} | {time.time() - t0:.1f}s", flush=True)

    print(f"tempo total: {(time.time() - started) / 60:.1f} min | melhor: {100 * best_points:.1f}% dos pontos")


if __name__ == "__main__":
    main()
