"""Assiste o treino ao vivo: joga sempre com a rede mais recente de checkpoints/.

A cada partida carrega o checkpoint mais novo e alterna o adversário entre o
`random` e o `heuristic`. Fechar a janela não para o treino.

Uso normal: abre junto com o treino, pelo treinar.sh. Sozinho:
    ../arena/.venv/bin/python assistir_treino.py
"""
import sys
import time
from itertools import cycle
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "arena"))

import pygame  # noqa: E402
from agent import Agent  # noqa: E402
from play import Window  # noqa: E402  (arena/play.py)
from tankgrid import TankGridConfig, TankGridGame  # noqa: E402
from tankgrid.agents import PolicyBot, make_bot  # noqa: E402
from ppo import MAX_STEPS  # noqa: E402

CHECKPOINTS = HERE / "checkpoints"
NAMES = ["1_professor/imitacao.pt", "2_pso/pso_temp_best.pt", "2_pso/pso_winner.pt",
         "3_ppo/ppo_best.pt", "3_ppo/ppo_last.pt", "4_ag/ga_best.pt"]
FPS = 20


def load_newest():
    """Agente do checkpoint mais novo, ou None se ainda não existe (ou está sendo gravado)."""
    try:
        path = max((CHECKPOINTS / n for n in NAMES if (CHECKPOINTS / n).exists()),
                   key=lambda p: p.stat().st_mtime)
        return Agent(str(path)), path.name
    except (ValueError, OSError, RuntimeError, EOFError):
        return None, None


def wait(window, seconds):
    """Espera sem travar a janela. False = janela fechada."""
    end = time.time() + seconds
    while time.time() < end:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
        window.clock.tick(20)
    return True


def main():
    torch.set_num_threads(1)
    window = Window("esperando o primeiro checkpoint...", FPS)
    opponents = cycle(["random", "heuristic"])
    seed = 0
    while True:
        agent, name = load_newest()
        if agent is None:
            if not wait(window, 1):
                break
            continue
        seed += 1
        opponent = next(opponents)
        game = TankGridGame(TankGridConfig(seed=seed, opponent=opponent, max_steps=MAX_STEPS,
                                           control="team", auto_upgrade=True, view_size=15), seed=seed)
        blue = PolicyBot(agent, view_size=15)
        red = make_bot(opponent, seed=seed + 1, view_size=15)
        blue.reset(seed + 1)
        red.reset(seed + 2)
        for tank in game.tanks:
            tank.auto = True

        closed = False
        while not game.done:
            pygame.display.set_caption(f"azul: {name} | vermelho: {opponent} | "
                                       f"placar {game.score[0]}-{game.score[1]} | passo {game.step_count}/{MAX_STEPS}")
            if not window.show(game):
                closed = True
                break
            actions = {}
            for tank in game.tanks:
                if tank.alive:
                    bot = blue if tank.team == 0 else red
                    actions[tank.id] = bot.act(game, tank)
            game.step(actions)
        if closed or not wait(window, 2):
            break
    pygame.quit()


if __name__ == "__main__":
    main()
