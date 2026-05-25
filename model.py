from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ActorNetwork(nn.Module):

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super(ActorNetwork, self).__init__()

        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.softmax(self.fc3(x))

        return x

class CriticNetwork(nn.Module):

    def __init__(self, state_dim: int) -> None:
        super(CriticNetwork, self).__init__()

        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class A2CAgent:

    def __init__(self, state_dim: int, action_dim: int) -> None:

        self.actor = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)

    def load_model(self, path: str | Path) -> None:
        checkpoint = torch.load(Path(path), map_location=torch.device("cpu"))

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint harus berupa dictionary state dict A2C.")

        actor_state = checkpoint.get("actor_state_dict", checkpoint.get("actor"))
        critic_state = checkpoint.get("critic_state_dict", checkpoint.get("critic"))

        if actor_state is None or critic_state is None:
            raise KeyError("Checkpoint harus memiliki actor_state_dict dan critic_state_dict.")

        self.actor.load_state_dict(actor_state)
        self.critic.load_state_dict(critic_state)
        self.actor.eval()
        self.critic.eval()

    def predict(self, state: np.ndarray | list[float]) -> int:
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            probs = self.actor(state_tensor)

        return torch.argmax(probs, dim=-1).item()

    def predict_with_probabilities(self, state: np.ndarray | list[float]) -> tuple[int, np.ndarray]:
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            probs = self.actor(state_tensor).squeeze(0).cpu().numpy()

        action = int(np.argmax(probs))
        return action, probs

    def value(self, state: np.ndarray | list[float]) -> float:
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            return float(self.critic(state_tensor).item())