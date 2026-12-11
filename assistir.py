"""Assiste o melhor indivíduo do AG usando o play.py da arena.

O play.py faz `from agent import Agent`; colocando esta pasta primeiro no
caminho, ele usa o agent.py daqui (com a CNN) em vez do da arena.

Uso:
    python assistir.py                       # contra o heuristic
    python assistir.py --opponent random
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "arena"))

import play  # noqa: E402  (arena/play.py)

if __name__ == "__main__":
    play.main(["--weights", str(HERE / "checkpoints" / "policy.pt")] + sys.argv[1:])
