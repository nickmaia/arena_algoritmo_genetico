"""Painel do treino: barra e contra quem ele está ganhando. Ctrl+C sai (o treino continua).

    python acompanhar.py
"""
import json
import re
import time
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / "checkpoints"
LAST = 10       # o placar soma as últimas 10 rodadas


def number(file, name):
    """Lê um número do CFG de um script, por exemplo "updates": 300."""
    return int(re.search(rf'"{name}": (\d+)', (HERE / file).read_text())[1])


STAGES = [  # (nome, começo da linha no log, total de rodadas, histórico com o placar)
    ("IMITAÇÃO: copiando o professor", "imitação ", number("imitar.py", "rounds"), "1_professor/imitacao_history.json"),
    ("PSO: procurando a melhor configuração", "iteração ",
     number("pso.py", "particles") * number("pso.py", "iterations"), "2_pso/pso_temp_history.json"),
    ("PPO: aprendendo a jogar melhor", "atualização ", number("ppo.py", "updates"), "3_ppo/ppo_history.json"),
    ("AG: refinando a rede", "geração ", number("ga.py", "generations"), "4_ag/ga_history.json"),
]


def load(name):
    try:
        return json.loads((CHECKPOINTS / name).read_text())
    except (OSError, ValueError):   # ainda não existe ou está sendo gravado
        return []


def verdict(rate):
    if rate >= 0.6:
        return "\033[32mGANHANDO\033[0m"
    if rate >= 0.4:
        return "\033[33mEMPATADO\033[0m"
    return "\033[31mPERDENDO\033[0m"


def row(name, wins, games):
    if games == 0:
        return f"  {name:24s} não jogou"
    filled = round(10 * wins / games)
    return (f"  {name:24s} {'█' * filled}{'░' * (10 - filled)} "
            f"ganhou {wins:3d} de {games:3d}   {verdict(wins / games)}")


def scoreboard(history):
    last = [h for h in history if "opponents" in h][-LAST:]
    total = lambda key, name: sum(h[key].get(name, 0) for h in last)  # noqa: E731
    played = {n: [total("train_wins", n), total("opponents", n)] for n in ("random", "heuristic", "self", "league")}
    if not list(CHECKPOINTS.glob("2_pso/pso_top_*.pt")):      # sem PSO, a liga é ele mesmo
        for k in (0, 1):
            played["self"][k] += played["league"][k]
        del played["league"]
    names = {"random": "Robô fácil (random)", "heuristic": "Robô forte (heuristic)",
             "self": "Ele mesmo", "league": "As 10 melhores redes"}
    lines = [f"CONTRA QUEM ELE ESTÁ GANHANDO (últimas {len(last)} rodadas)", ""]
    return lines + [row(names[n], *played[n]) for n in played]


def panel():
    log = CHECKPOINTS / "treino.log"
    lines = log.read_text().splitlines() if log.exists() else []
    current = None
    for stage in STAGES:
        rounds = [line for line in lines if line.startswith(stage[1])]
        if rounds:
            current = (*stage, rounds)
    if current is None:
        return "Começando o treino..."

    title, _, total, history_name, rounds = current
    seconds = [float(m[1]) for m in (re.search(r"\| ([\d.]+)s\b", line) for line in rounds) if m]
    out = [title, "", tqdm.format_meter(len(rounds), total, sum(seconds), ncols=75), ""]
    if len(rounds) >= total:
        out.append("\033[32mEsta etapa TERMINOU!\033[0m")
    elif seconds:
        left = sum(seconds[-20:]) / len(seconds[-20:]) * (total - len(rounds))
        end = time.strftime("%H:%M", time.localtime(time.time() + left))
        out.append(f"Termina por volta das {end} (faltam {left / 60:.0f} min)")

    history = load(history_name)
    if any("opponents" in h for h in history):
        out += ["", *scoreboard(history)]
    if history_name == "1_professor/imitacao_history.json" and history:
        out += ["", f"Faz igual ao professor em {100 * history[-1]['accuracy']:.0f}% das jogadas"]
    tests = [re.search(r"vitórias (\d+)/(\d+)", line) for line in rounds if "||" in line]
    tests = [m for m in tests if m]
    if tests:
        out += ["", "PROVA (contra o robô forte)", "",
                row("Última prova", int(tests[-1][1]), int(tests[-1][2])),
                row("Primeira prova", int(tests[0][1]), int(tests[0][2]))]
    return "\n".join(out)


if __name__ == "__main__":
    try:
        while True:
            print("\033[2J\033[H" + panel() + "\n\n(Ctrl+C sai; o treino continua)", flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        print()
