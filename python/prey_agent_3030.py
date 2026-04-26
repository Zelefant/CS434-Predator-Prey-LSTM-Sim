from __future__ import annotations

import argparse
import json
import math
import os
import socket
import threading
from collections import deque
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

#  Agent and sim config
class Config:
    # Network
    OBS_DIM:     int   = 12
    ACTION_DIM:  int   = 4
    HIDDEN_DIM:  int   = 128
    LSTM_LAYERS: int   = 1

    # PPO hyper-parameters
    LR:            float = 1e-4
    GAMMA:         float = 0.99
    GAE_LAMBDA:    float = 0.95
    CLIP_EPS:      float = 0.1
    ENTROPY_COEF:  float = 0.05
    VALUE_COEF:    float = 0.5
    MAX_GRAD_NORM: float = 0.5
    PPO_EPOCHS:    int   = 4
    MINI_BATCH:    int   = 32
    ROLLOUT_STEPS: int   = 256

    # Environment
    MAZE_SIZE:         int   = 30
    MAX_EPISODE_STEPS: int   = 600
    MAX_DIST:          float = math.sqrt(2) * 30

    # Socket
    HOST: str = "127.0.0.1"
    PORT: int = 5000

    # Checkpointing
    SAVE_INTERVAL: int = 5
    CHECKPOINT:    str = "prey_lstm_3030.pt"


cfg    = Config()
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]


#  Network
class LSTMPolicy(nn.Module):

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dim: int, lstm_layers: int = 1) -> None:
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.lstm_layers = lstm_layers

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.lstm   = nn.LSTM(hidden_dim, hidden_dim,
                              num_layers=lstm_layers, batch_first=True)
        self.actor  = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    # Forward
    def forward(
        self,
        obs:    torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)
        B, T, _ = obs.shape
        feat = self.encoder(obs.view(B * T, -1)).view(B, T, -1)
        if hidden is None:
            hidden = self.init_hidden(B, obs.device)
        out, hidden = self.lstm(feat, hidden)
        last   = out[:, -1, :]
        return self.actor(last), self.critic(last).squeeze(-1), hidden

    # Sampling
    @torch.no_grad()
    def act(
        self,
        obs:    torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[int, float, float, Tuple[torch.Tensor, torch.Tensor]]:
        logits, value, hidden = self.forward(obs, hidden)
        dist   = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    # Evaluate for PPO loss
    def evaluate(
        self,
        obs:     torch.Tensor,
        actions: torch.Tensor,
        hidden:  Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, _ = self.forward(obs, hidden)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), value, dist.entropy()

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=device)
        return z, z.clone()


# Observation preprocessing
def preprocess(obs: dict) -> np.ndarray:
    ms = cfg.MAZE_SIZE
    pt = obs["prey_tile"]
    pd = obs["predator_tile"]
    w  = obs["walls"]
    return np.array([
        pt[0] / ms, pt[1] / ms,
        pd[0] / ms, pd[1] / ms,
        (pd[0] - pt[0]) / ms, (pd[1] - pt[1]) / ms,
        obs["distance"] / cfg.MAX_DIST,
        float(w.get("UP",    False)),
        float(w.get("DOWN",  False)),
        float(w.get("LEFT",  False)),
        float(w.get("RIGHT", False)),
        obs.get("step", 0) / cfg.MAX_EPISODE_STEPS,
    ], dtype=np.float32)

class RolloutBuffer:
    def __init__(self) -> None:
        self.obs:       list = []
        self.actions:   list = []
        self.log_probs: list = []
        self.rewards:   list = []
        self.values:    list = []
        self.dones:     list = []

    def add(self, obs, action, log_prob, reward, value, done) -> None:
        self.obs.append(obs);       self.actions.append(action)
        self.log_probs.append(log_prob); self.rewards.append(reward)
        self.values.append(value);  self.dones.append(done)

    def clear(self) -> None:
        self.__init__()

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_returns_and_advantages(
        self, last_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        rewards    = np.array(self.rewards, dtype=np.float32)
        values     = np.array(self.values,  dtype=np.float32)
        dones      = np.array(self.dones,   dtype=np.float32)
        advantages = np.zeros_like(rewards)
        gae        = 0.0
        for t in reversed(range(len(rewards))):
            nv  = last_value if t == len(rewards) - 1 else values[t + 1]
            nd  = dones[t]
            gae = (rewards[t] + cfg.GAMMA * nv * (1 - nd) - values[t]
                   + cfg.GAMMA * cfg.GAE_LAMBDA * (1 - nd) * gae)
            advantages[t] = gae
        return advantages + values, advantages

class PPOTrainer:
    def __init__(self, policy: LSTMPolicy, device: torch.device) -> None:
        self.policy    = policy
        self.device    = device
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.LR)

    def update(self, buffer: RolloutBuffer, last_value: float) -> dict:
        returns, advantages = buffer.compute_returns_and_advantages(last_value)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t  = torch.tensor(np.stack(buffer.obs),  device=self.device)
        act_t  = torch.tensor(buffer.actions,        device=self.device, dtype=torch.long)
        lp_t   = torch.tensor(buffer.log_probs,      device=self.device)
        ret_t  = torch.tensor(returns,               device=self.device)
        adv_t  = torch.tensor(advantages,            device=self.device)

        N = len(buffer)
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        n_upd  = 0

        for _ in range(cfg.PPO_EPOCHS):
            for start in range(0, N, cfg.MINI_BATCH):
                idx = torch.randperm(N)[start : start + cfg.MINI_BATCH]

                new_lp, value, entropy = self.policy.evaluate(
                    obs_t[idx].unsqueeze(1), act_t[idx]
                )
                ratio  = (new_lp - lp_t[idx]).exp()
                adv_b  = adv_t[idx]
                p_loss = -torch.min(
                    ratio * adv_b,
                    torch.clamp(ratio, 1 - cfg.CLIP_EPS, 1 + cfg.CLIP_EPS) * adv_b
                ).mean()
                v_loss = F.mse_loss(value, ret_t[idx])
                e_loss = -entropy.mean()
                loss   = p_loss + cfg.VALUE_COEF * v_loss + cfg.ENTROPY_COEF * e_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.MAX_GRAD_NORM)
                self.optimizer.step()

                totals["policy_loss"] += p_loss.item()
                totals["value_loss"]  += v_loss.item()
                totals["entropy"]     += -e_loss.item()
                n_upd += 1

        return {k: v / n_upd for k, v in totals.items()}

# This will connect to the Godot socket
class GodotConnection:

    def __init__(self, host: str, port: int) -> None:
        self._host   = host
        self._port   = port
        self._conn:  Optional[socket.socket] = None
        self._lock   = threading.Lock()
        self._buffer = ""

    # Lifecycle
    def wait_for_client(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._host, self._port))
        srv.listen(1)
        print(f"[Agent] Listening on {self._host}:{self._port} – waiting for Godot …")
        conn, addr = srv.accept()
        conn.setblocking(True)
        self._conn = conn
        srv.close()
        print(f"[Agent] Godot connected from {addr}")

    def close(self) -> None:
        if self._conn:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    # I/O
    def recv(self) -> dict:
        while "\n" not in self._buffer:
            chunk = self._conn.recv(4096).decode("utf-8")
            if not chunk:
                raise ConnectionResetError("Godot disconnected.")
            self._buffer += chunk
        idx, self._buffer = self._buffer.index("\n"), self._buffer
        line         = self._buffer[:idx].strip()
        self._buffer = self._buffer[idx + 1:]
        return json.loads(line)

    def send(self, payload: dict) -> None:
        """Send one JSON line to Godot."""
        msg = json.dumps(payload) + "\n"
        with self._lock:
            self._conn.sendall(msg.encode("utf-8"))

    # Convenience wrappers
    def send_action(self, action: str) -> None:
        self.send({"action": action})

    def send_ready(self) -> None:
        self.send({"ready": True})
        print("[Agent] Sent 'ready' – Godot will unpause now.")

class Agent:
    def __init__(self, eval_mode: bool = False,
                 load_path: Optional[str] = None) -> None:
        self.eval_mode = eval_mode
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Agent] Device: {self.device}")

        self.policy = LSTMPolicy(
            cfg.OBS_DIM, cfg.ACTION_DIM, cfg.HIDDEN_DIM, cfg.LSTM_LAYERS
        ).to(self.device)

        if load_path and os.path.exists(load_path):
            self._load(load_path)
            print(f"[Agent] Loaded checkpoint: {load_path}")

        self.trainer = None if eval_mode else PPOTrainer(self.policy, self.device)
        self.buffer  = RolloutBuffer()
        self.conn    = GodotConnection(cfg.HOST, cfg.PORT)

        self.episode:     int   = 0
        self.total_steps: int   = 0
        self.ep_rewards:  deque = deque(maxlen=100)
        self.ep_lengths:  deque = deque(maxlen=100)

    # Entry point
    def run(self) -> None:
        # Block here until Godot establishes the TCP connection
        self.conn.wait_for_client()

        # Signal Godot that we are ready for round 1 to begin
        print("[Agent] Sending initial 'ready' for round 1 …")
        self.conn.send_ready()

        try:
            while True:
                self._run_episode()
        except (ConnectionResetError, BrokenPipeError) as exc:
            print(f"[Agent] Connection lost: {exc}")
        finally:
            self.conn.close()

    # Single round
    def _run_episode(self) -> None:
        self.episode += 1
        ep_reward     = 0.0
        ep_steps      = 0
        hidden        = self.policy.init_hidden(1, self.device)
        last_obs_t    = None

        while True:
            # receive step
            packet  = self.conn.recv()
            obs_raw = packet["observation"]
            reward  = float(packet["reward"])
            done    = bool(packet["done"])

            obs_np   = preprocess(obs_raw)
            obs_t    = torch.tensor(obs_np, device=self.device).unsqueeze(0)
            last_obs_t = obs_t

            # select action
            if self.eval_mode:
                with torch.no_grad():
                    logits, _, hidden = self.policy(obs_t, hidden)
                    action_idx        = logits.argmax(-1).item()
                log_p = value = 0.0
            else:
                action_idx, log_p, value, hidden = self.policy.act(obs_t, hidden)

            # Send action to Godot
            self.conn.send_action(ACTIONS[action_idx])

            # Buffer
            if not self.eval_mode:
                self.buffer.add(obs_np, action_idx, log_p, reward, value, done)

            ep_reward        += reward
            ep_steps         += 1
            self.total_steps += 1

            # Mid-round PPO update
            if (not self.eval_mode
                    and not done
                    and len(self.buffer) >= cfg.ROLLOUT_STEPS):
                with torch.no_grad():
                    _, last_val, _ = self.policy(obs_t, hidden)
                stats = self.trainer.update(self.buffer, last_val.item())
                self.buffer.clear()
                self._log_update(stats)

            if done:
                break

        # Round End
        self.ep_rewards.append(ep_reward)
        self.ep_lengths.append(ep_steps)
        self._log_episode(ep_reward, ep_steps)

        # PPO update 
        if not self.eval_mode and len(self.buffer) > 0:
            stats = self.trainer.update(self.buffer, last_value=0.0)
            self.buffer.clear()
            self._log_update(stats)

        # Save Checkpoint system
        if (not self.eval_mode
                and self.episode % cfg.SAVE_INTERVAL == 0):
            self._save(cfg.CHECKPOINT)


        self.conn.send_ready()

    # Log
    def _log_episode(self, reward: float, steps: int) -> None:
        mode  = "EVAL" if self.eval_mode else "TRAIN"
        avg_r = float(np.mean(self.ep_rewards)) if self.ep_rewards else 0.0
        avg_l = float(np.mean(self.ep_lengths)) if self.ep_lengths else 0.0
        print(
            f"[{mode}] Ep {self.episode:5d} | steps {steps:4d} | "
            f"reward {reward:+7.2f} | avg100 r {avg_r:+7.2f} | "
            f"avg100 len {avg_l:5.1f} | total steps {self.total_steps:,}"
        )

    def _log_update(self, stats: dict) -> None:
        print(
            f"  [PPO] p_loss {stats['policy_loss']:.4f} | "
            f"v_loss {stats['value_loss']:.4f} | "
            f"entropy {stats['entropy']:.4f}"
        )

    # Checkpoint system to save to file
    def _save(self, path: str) -> None:
        torch.save({
            "policy":      self.policy.state_dict(),
            "optimizer":   self.trainer.optimizer.state_dict() if self.trainer else None,
            "episode":     self.episode,
            "total_steps": self.total_steps,
        }, path)
        print(f"[Agent] Checkpoint saved → {path}")

    def _load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.episode     = ckpt.get("episode",     0)
        self.total_steps = ckpt.get("total_steps", 0)

#  Entry point
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM Prey Agent (PPO)")
    p.add_argument("--eval",  action="store_true",
                   help="Evaluation mode – no gradient updates.")
    p.add_argument("--load",  type=str, default=None,
                   help="Checkpoint path to load.")
    p.add_argument("--host",  type=str, default=cfg.HOST)
    p.add_argument("--port",  type=int, default=cfg.PORT)
    return p.parse_args()


if __name__ == "__main__":
    args     = parse_args()
    cfg.HOST = args.host
    cfg.PORT = args.port
    Agent(eval_mode=args.eval, load_path=args.load).run()