"""Agente do AG: mesma interface do `arena/agent.py`, rede trocada por uma CNN pequena.

Contrato do torneio (igual ao da arena):
    Agent(weights_path, device).reset(seed) / .act(obs) -> int em 0..80

A observação (41, 15, 15) tem 16 canais espaciais (muros, formas, tanques,
torres, tiros...) e 25 escalares repetidos no plano (vida, nível, placar...).
A CNN olha os 16 espaciais; os 25 escalares entram direto na camada final.

Papéis: em cada passo do mundo, os 2 primeiros tanques vivos são de torre e o 3º é
o vigia (protege os outros e farma). O papel entra na rede como um escalar a mais.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

N_CHANNELS = 41
N_SPATIAL = 16
VIEW_SIZE = 15
N_ACTIONS = 81
N_INPUT = N_CHANNELS + 1    # observação + papel do tanque
TIME_CHANNEL = 22           # escalar com o tempo da partida
GUARD_TURN = 2              # o 3º tanque a decidir no passo é o vigia


class RoleTracker:
    """Descobre o papel do tanque pela ordem em que os tanques decidem.

    O `act` só recebe a observação, sem o número do tanque. Mas os 3 decidem em
    sequência, e o tempo da partida só muda quando o mundo avança.
    """

    def __init__(self):
        self.time = None
        self.turn = 0

    def add_role(self, obs):
        """Devolve a observação com o canal do papel: 0 = torre, 1 = vigia."""
        time = float(obs[TIME_CHANNEL, 0, 0])
        self.turn = self.turn + 1 if time == self.time else 0
        self.time = time
        role = np.full((1, VIEW_SIZE, VIEW_SIZE), float(self.turn == GUARD_TURN), dtype=np.float32)
        return np.concatenate([obs, role])


class PolicyNet(nn.Module):
    def __init__(self, n_actions: int = N_ACTIONS):
        super().__init__()
        # a 1ª camada mantém 15x15 para não perder a posição exata dos alvos
        self.conv1 = nn.Conv2d(N_SPATIAL, 24, kernel_size=3, padding=1)  # 15x15
        self.conv2 = nn.Conv2d(24, 32, kernel_size=3, stride=2)          # 15x15 -> 7x7
        n_scalars = N_INPUT - N_SPATIAL
        self.fc1 = nn.Linear(32 * 7 * 7 + n_scalars, 128)
        self.fc = nn.Linear(128, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        spatial = obs[:, :N_SPATIAL]
        scalars = obs[:, N_SPATIAL:, 0, 0]  # constantes no plano: basta um ponto
        x = torch.relu(self.conv1(spatial))
        x = torch.relu(self.conv2(x))
        x = torch.cat([x.flatten(1), scalars], dim=1)
        return self.fc(torch.relu(self.fc1(x)))


class Agent:
    """Carrega `policy.pt` e joga uma partida."""

    on_policy = True  # o adaptador do torneio amostra em vez de argmax

    def __init__(self, weights_path: str = "checkpoints/policy.pt",
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.net = PolicyNet().to(self.device)
        state = torch.load(str(weights_path), map_location=self.device,
                           weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.net.load_state_dict(state)
        self.net.eval()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(0)
        self.roles = RoleTracker()

    def reset(self, seed: int | None = None) -> None:
        self.roles = RoleTracker()
        if seed is not None:
            self._generator.manual_seed(int(seed))

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        x = torch.as_tensor(self.roles.add_role(obs), dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        logits = self.net(x).squeeze(0)
        if greedy:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1,
                                   generator=self._generator)
        return int(action.item())


if __name__ == "__main__":
    net = PolicyNet()
    print("pesos:", sum(p.numel() for p in net.parameters()))
    print("saída:", net(torch.zeros(2, N_INPUT, VIEW_SIZE, VIEW_SIZE)).shape)
