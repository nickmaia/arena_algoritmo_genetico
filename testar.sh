#!/bin/bash
# Primeiro teste, sem PSO nem AG (imitação -> PPO) e abre a janela para assistir ao vivo.
#   bash testar.sh
cd "$(dirname "$0")"
PY=../arena/.venv/bin/python
mkdir -p checkpoints

$PY assistir_treino.py &
JANELA=$!
trap 'kill $JANELA 2>/dev/null' EXIT

# as barras tqdm aparecem no terminal; as linhas detalhadas vão para o log
($PY imitar.py && $PY ppo.py) > checkpoints/treino.log
