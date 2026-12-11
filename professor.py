"""Professor: bot de regras com papéis, para a rede imitar.

Dos tanques vivos do time, os 2 primeiros são de torre (tomam e defendem as torres)
e o 3º é o vigia (fica nas torres, junto do aliado mais ameaçado, e farma dali).
Reaproveita a mira e a navegação do HeuristicBot da arena.

Uso, para medir contra o heuristic (não usa torch):
    ../arena/.venv/bin/python professor.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arena"))
from tankgrid import TankGridConfig, TankGridGame  # noqa: E402
from tankgrid.agents import HeuristicBot, make_bot  # noqa: E402
from tankgrid.classes import DIRS, bullet_range  # noqa: E402
from tankgrid.game import chebyshev  # noqa: E402


class RoleBot(HeuristicBot):
    name = "professor"

    def act(self, game, tank):
        if not tank.alive:
            return (0, 0, 0)
        # o Esmagador não atira: joga com as regras originais
        if not tank.klass.barrels:
            return super().act(game, tank)
        alive = [t for t in game.team_tanks(tank.team) if t.alive]
        turn = alive.index(tank)
        reach = bullet_range(tank.klass, tank.points)

        if tank.hp < self.retreat_hp * tank.max_hp:     # pouca vida: volta para a base
            enemy = self._nearest_enemy(game, tank, reach)
            move = self._descend(game, tank, game.dist_to_base[tank.team])
            return (move, self._shot_at(tank, enemy.x, enemy.y, move) if enemy else 0, 0)
        if turn == 2:
            return self._guard(game, tank, alive[:2], reach)
        return self._tower(game, tank, turn, reach)

    # ---------- tanque de torre ----------

    def _tower(self, game, tank, turn, reach):
        dist = lambda t: int(game.dist_to_tower[t.index][tank.y, tank.x])  # noqa: E731
        targets = sorted((t for t in game.towers if t.owner != tank.team), key=dist)
        if targets:
            # o segundo tanque vai para outra torre, se houver
            tower = targets[min(turn, len(targets) - 1)]
        else:
            tower = sorted(game.towers, key=dist)[0]    # todas nossas: defende a mais próxima
        tx, ty = min(tower.cells, key=lambda c: chebyshev(c[0], c[1], tank.x, tank.y))

        enemy = self._nearest_enemy(game, tank, min(reach, 9))
        far = dist(tower) > 6
        if far:
            move = self._descend(game, tank, game.dist_to_tower[tower.index])
        elif enemy is not None:
            move = self._approach_align(game, tank, enemy.x, enemy.y, 4)
        elif targets:
            move = self._approach_align(game, tank, tx, ty, 3)
        else:
            move = 0

        shoot = self._shot_at(tank, enemy.x, enemy.y, move) if enemy else 0
        if not shoot and targets and chebyshev(tank.x, tank.y, tx, ty) <= reach:
            shoot = self._shot_at(tank, tx, ty, move)
        if not shoot:   # no caminho, atira no que estiver por perto
            shape = self._nearest_shape(game, tank, 4, invader=True) or self._nearest_shape(game, tank, 4)
            if shape is not None:
                shoot = self._shot_at(tank, shape.x, shape.y, move)
                if far and move == 0:
                    move = self._approach_align(game, tank, shape.x, shape.y, 2)
        return (move, shoot, 0)

    # ---------- vigia ----------

    def _guard(self, game, tank, allies, reach):
        """Fica nas torres, sempre junto do aliado mais ameaçado."""
        enemies = [t for t in game.tanks if t.alive and t.team != tank.team]

        def danger(ally):   # inimigo mais perto do aliado; sem inimigo, o aliado mais próximo
            d = min((chebyshev(ally.x, ally.y, e.x, e.y) for e in enemies), default=99)
            return (d if d <= 12 else 99, chebyshev(ally.x, ally.y, tank.x, tank.y))

        ally = min(allies, key=danger)
        tower = min(game.towers, key=lambda t: int(game.dist_to_tower[t.index][ally.y, ally.x]))
        dist_map = game.dist_to_tower[tower.index]
        away = int(dist_map[tank.y, tank.x]) > 6
        enemy = self._nearest_enemy(game, tank, min(reach, 9))
        shape = self._nearest_shape(game, tank, 4, invader=True) or self._nearest_shape(game, tank, 6)

        if enemy is not None and not away:      # protege: briga com quem chegar perto
            move = self._approach_align(game, tank, enemy.x, enemy.y, 4)
            return (move, self._shot_at(tank, enemy.x, enemy.y, move), 0)
        if away or chebyshev(ally.x, ally.y, tank.x, tank.y) > 5:   # vai para junto do aliado
            move = self._descend(game, tank, dist_map)
            target = enemy or shape
            return (move, self._shot_at(tank, target.x, target.y, move) if target else 0, 0)
        if tower.owner != tank.team:            # ajuda a tomar a torre
            tx, ty = min(tower.cells, key=lambda c: chebyshev(c[0], c[1], tank.x, tank.y))
            move = self._approach_align(game, tank, tx, ty, 3)
            return (move, self._shot_at(tank, tx, ty, move), 0)
        if shape is not None:                   # torre nossa e calma: farma dali
            move = self._approach_align(game, tank, shape.x, shape.y, 2)
            dx, dy = DIRS[move]
            if int(dist_map[tank.y + dy, tank.x + dx]) > 6:
                move = 0
            return (move, self._shot_at(tank, shape.x, shape.y, move), 0)
        return (0, 0, 0)


def measure(make_blue, opponent, games):
    """Vitórias, fração de pontos e onde cada tanque do azul fica."""
    wins, points, where = 0, [], [[0, 0, 0] for _ in range(3)]
    for seed in range(5_000_000, 5_000_000 + games):
        game = TankGridGame(TankGridConfig(seed=seed, opponent=opponent, max_steps=800), seed=seed)
        blue, red = make_blue(seed + 1), make_bot(opponent, seed=seed + 2)
        for tank in game.tanks:
            tank.auto = True
        while not game.done:
            game.step({t.id: (blue if t.team == 0 else red).act(game, t) for t in game.tanks if t.alive})
            mine = game.team_tanks(0)
            for i, t in enumerate(mine):
                if t.alive:
                    where[i][0] += 1
                    where[i][1] += min(int(d[t.y, t.x]) for d in game.dist_to_tower) <= 6
                    where[i][2] += any(a.alive and a is not t and chebyshev(a.x, a.y, t.x, t.y) <= 6
                                       for a in mine[:2])
        wins += game.winner == 0
        total = sum(game.score)
        points.append(game.score[0] / total if total else 0.5)
    print(f"  contra {opponent}: {wins}/{games} vitórias | {100 * sum(points) / games:.1f}% dos pontos")
    for i, (n, tower, near) in enumerate(where):
        print(f"    tanque {i}: perto de torre {100 * tower / n:.0f}% | perto de um tanque de torre {100 * near / n:.0f}%")


if __name__ == "__main__":
    print("professor")
    for opponent in ("random", "heuristic"):
        measure(lambda seed: RoleBot(seed=seed), opponent, 40)
    print("heuristic original, para comparar")
    measure(lambda seed: HeuristicBot(seed=seed), "heuristic", 40)
