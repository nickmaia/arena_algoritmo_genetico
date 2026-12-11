#!/bin/bash
# Treina tudo (imitação -> PSO -> PPO -> AG) e abre a janela para assistir ao vivo.
#   bash treinar.sh
cd "$(dirname "$0")"
PY=../arena/.venv/bin/python
mkdir -p checkpoints

$PY assistir_treino.py &
JANELA=$!
trap 'kill $JANELA 2>/dev/null' EXIT

# as barras tqdm aparecem no terminal; as linhas detalhadas vão para o log
([ -f checkpoints/1_professor/imitacao.pt ] || $PY imitar.py; $PY pso.py && $PY ppo.py && $PY ga.py) > checkpoints/treino.log
