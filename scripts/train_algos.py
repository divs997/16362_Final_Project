"""Train PPO, SAC, and TD3 on the same navigation task and compare actor weights.

The actor hidden size is [64, 64] with ReLU for all three. Everything else
stays at the Stable-Baselines3 default for that algorithm. Evaluation uses
one shared set of start seeds and a deterministic action.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.env import NavEnv
from nav.weights import ACTOR_PREFIXES, actor_change, layer_rows, select_actor

ALGORITHMS = ("ppo", "sac", "td3")
ACTOR_ARCH = [64, 64]


def main() -> None:
    args = _parse_args()
    models_dir = ROOT / "models"
    outputs_dir = ROOT / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        _resume_sac(args, models_dir, outputs_dir)
        return

    rows = []
    for name in ALGORITHMS:
        print(f"training {name} for {args.timesteps} steps", flush=True)
        rows.append(_train_one(name, args.timesteps, args.seed, args.eval_episodes, models_dir))

    payload = {
        "timesteps": args.timesteps,
        "seed": args.seed,
        "eval_episodes": args.eval_episodes,
        "actor_arch": ACTOR_ARCH,
        "activation": "ReLU",
        "algorithms": rows,
    }
    report_path = outputs_dir / "weight_compare.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    figure_path = outputs_dir / "weight_compare.png"
    _plot(rows, figure_path, args.eval_episodes)
    _print_table(rows)
    print(f"saved={report_path}")
    print(f"figure={figure_path}")


def _resume_sac(args: argparse.Namespace, models_dir: Path, outputs_dir: Path) -> None:
    """Keep training the saved SAC policy until it is reliable or the budget ends."""
    env = Monitor(NavEnv())
    model = SAC.load(models_dir / "sac", env=env, device="cpu")
    history = []
    print(f"loaded sac at {model.num_timesteps} steps", flush=True)
    score = _evaluate(model, args.eval_episodes, seed=10_000)
    history.append({"timesteps": int(model.num_timesteps), **score})
    _print_score(history[-1])
    trained = 0
    while trained < args.timesteps and score["success_rate"] < args.target_success:
        chunk = min(args.chunk, args.timesteps - trained)
        print(f"training sac for {chunk} more steps", flush=True)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        trained += chunk
        model.save(models_dir / "sac")
        torch.save(
            select_actor(model.policy.state_dict(), ACTOR_PREFIXES["sac"]),
            models_dir / "sac_actor.pt",
        )
        score = _evaluate(model, args.eval_episodes, seed=10_000)
        history.append({"timesteps": int(model.num_timesteps), **score})
        _print_score(history[-1])
        _write_sac_curve(history, outputs_dir)
    _write_sac_curve(history, outputs_dir)
    print(f"sac_timesteps={model.num_timesteps} success={score['success_rate']:.2f}", flush=True)


def _print_score(row: dict) -> None:
    print(
        f"steps={row['timesteps']} return={row['eval_return']:.2f} "
        f"success={row['success_rate']:.2f} dist={row['final_dist']:.2f}",
        flush=True,
    )


def _write_sac_curve(history: list[dict], outputs_dir: Path) -> None:
    path = outputs_dir / "sac_continue.json"
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(
        [row["timesteps"] for row in history],
        [row["success_rate"] for row in history],
        color="#1d4e89",
        marker="o",
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("success rate")
    ax.set_title("SAC on the shared eval starts")
    fig.tight_layout()
    fig.savefig(outputs_dir / "sac_continue.png", dpi=140)
    plt.close(fig)


def _train_one(
    name: str,
    timesteps: int,
    seed: int,
    eval_episodes: int,
    models_dir: Path,
) -> dict:
    env = Monitor(NavEnv())
    model = _build(name, env, seed, timesteps)
    initial = select_actor(model.policy.state_dict(), ACTOR_PREFIXES[name])
    model.learn(total_timesteps=timesteps, progress_bar=False)
    trained = select_actor(model.policy.state_dict(), ACTOR_PREFIXES[name])
    change = actor_change(initial, trained)
    evaluation = _evaluate(model, eval_episodes, seed=10_000)
    model.save(models_dir / name)
    torch.save(trained, models_dir / f"{name}_actor.pt")
    learning_rate = model.learning_rate
    if callable(learning_rate):
        learning_rate = float(learning_rate(1.0))
    return {
        "algorithm": name,
        "learning_rate": float(learning_rate),
        **{key: float(value) for key, value in change.items()},
        **evaluation,
        "layers": layer_rows(trained),
    }


def _build(name: str, env: Monitor, seed: int, timesteps: int):
    if name == "ppo":
        n_steps = min(2048, timesteps)
        return PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            n_steps=n_steps,
            batch_size=min(64, n_steps),
            policy_kwargs=_policy_kwargs(name),
            verbose=0,
        )
    if name == "sac":
        return SAC(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            policy_kwargs=_policy_kwargs(name),
            verbose=0,
        )
    if name == "td3":
        return TD3(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            policy_kwargs=_policy_kwargs(name),
            verbose=0,
        )
    raise ValueError(f"unknown algorithm {name}")


def _policy_kwargs(name: str) -> dict:
    if name == "ppo":
        net_arch = dict(pi=list(ACTOR_ARCH), vf=list(ACTOR_ARCH))
    else:
        net_arch = dict(pi=list(ACTOR_ARCH), qf=list(ACTOR_ARCH))
    return {"net_arch": net_arch, "activation_fn": torch.nn.ReLU}


def _evaluate(model, episodes: int, seed: int) -> dict[str, float]:
    env = NavEnv()
    returns = []
    successes = []
    distances = []
    for index in range(episodes):
        observation, _ = env.reset(seed=seed + index)
        total = 0.0
        success = False
        dist = 0.0
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            success = bool(info["success"])
            dist = float(info["dist"])
            done = terminated or truncated
        returns.append(total)
        successes.append(float(success))
        distances.append(dist)
    return {
        "eval_return": float(np.mean(returns)),
        "success_rate": float(np.mean(successes)),
        "final_dist": float(np.mean(distances)),
    }


def _plot(rows: list[dict], path: Path, eval_episodes: int) -> None:
    names = [row["algorithm"].upper() for row in rows]
    x = np.arange(len(names))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))

    axes[0].bar(x - width / 2, [row["init_l2"] for row in rows], width, color="#94a3b8", label="at init")
    axes[0].bar(x + width / 2, [row["final_l2"] for row in rows], width, color="#1d4e89", label="after training")
    axes[0].set_ylabel("actor L2 norm")
    axes[0].set_xticks(x, names)
    axes[0].legend(frameon=False)
    axes[0].set_title("Policy weight magnitude")

    axes[1].bar(x, [row["success_rate"] for row in rows], color="#2b8a3e")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("success rate")
    axes[1].set_xticks(x, names)
    axes[1].set_title(f"Success on {eval_episodes} shared starts")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _print_table(rows: list[dict]) -> None:
    header = (
        f"{'algo':<6} {'params':>8} {'init_l2':>8} {'final_l2':>9} "
        f"{'delta_l2':>9} {'rel':>7} {'return':>8} {'success':>8} {'dist':>7}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['algorithm']:<6} {int(row['numel']):>8} {row['init_l2']:8.2f} "
            f"{row['final_l2']:9.2f} {row['delta_l2']:9.2f} {row['relative_delta']:7.3f} "
            f"{row['eval_return']:8.2f} {row['success_rate']:8.2f} {row['final_dist']:7.2f}"
        )
    print("actor layers (l2):")
    for row in rows:
        parts = [
            f"{layer['name']}={layer['l2']:.2f}"
            for layer in row["layers"]
            if str(layer["name"]).endswith("weight")
        ]
        print(f"  {row['algorithm']}: " + ", ".join(parts))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PPO, SAC, and TD3 actor weights.")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="Continue the saved SAC policy.")
    parser.add_argument("--chunk", type=int, default=20_000)
    parser.add_argument("--target-success", type=float, default=0.8)
    return parser.parse_args()


if __name__ == "__main__":
    main()
