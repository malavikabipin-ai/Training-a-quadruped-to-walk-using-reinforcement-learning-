"""Train the Sesame quadruped on the GPU with Brax PPO (asymmetric actor-critic).

Example (full run):
  python -m sesame_gpu.train --num-envs 4096 --timesteps 200000000 --out runs/gpu1
Quick smoke test on any machine:
  python -m sesame_gpu.train --smoke
"""
import argparse, functools, json, os, pickle, time

import jax
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from sesame_gpu.sesame_env import SesameWalk


def make_networks(init_noise_std=0.3, **kw):
    return functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=(128, 128, 128, 128),
        value_hidden_layer_sizes=(256, 256, 256, 256, 256),
        policy_obs_key="state", value_obs_key="privileged_state",
        init_noise_std=init_noise_std, **kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--timesteps", type=int, default=100_000_000)
    p.add_argument("--out", default="runs/gpu1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=1e-3, help="lower = less random exploration noise")
    p.add_argument("--init-noise-std", type=float, default=0.3, help="starting size of the action noise")
    p.add_argument("--num-evals", type=int, default=20)
    p.add_argument("--resume", default=None, help="path to params.pkl from an earlier run")
    p.add_argument("--no-randomize", action="store_true")
    p.add_argument("--backend", choices=["warp", "jax"], default="warp", help="MuJoCo Warp (default) or MJX/JAX")
    p.add_argument("--env-cfg", default="{}", help="JSON of env config overrides")
    p.add_argument("--smoke", action="store_true", help="tiny CPU-friendly test run")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cfg = json.loads(a.env_cfg)
    if a.no_randomize:
        cfg["randomize"] = False
    cfg.setdefault("impl", a.backend)
    # Warp shares ONE contact buffer across all envs, so size it for the whole batch
    cfg.setdefault("naconmax", 16 * max(a.num_envs, 128))
    env = SesameWalk(**cfg)
    print("devices:", jax.devices(), flush=True)

    kw = dict(num_envs=a.num_envs, num_timesteps=a.timesteps, num_evals=a.num_evals,
              episode_length=env.cfg["episode_length"], learning_rate=a.lr, entropy_cost=a.entropy,
              discounting=0.97, unroll_length=20, batch_size=256, num_minibatches=32,
              num_updates_per_batch=4, clipping_epsilon=0.2, normalize_observations=True,
              reward_scaling=1.0, seed=a.seed, num_eval_envs=128, max_grad_norm=1.0,
              deterministic_eval=True)   # log what the viewer shows: plain best action, no sampling noise
    if a.smoke:
        kw.update(num_envs=32, num_timesteps=32 * 20 * 4 * 3, num_evals=2, batch_size=16,
                  num_minibatches=2, unroll_length=10, num_eval_envs=8, episode_length=100)
        kw["num_timesteps"] = 16 * 10 * 2 * 8 * 2
    if a.resume:
        with open(a.resume, "rb") as f:
            kw["restore_params"] = pickle.load(f)

    t0 = time.time()
    best = {"r": -1e9}

    def progress(step, metrics):
        keys = ["eval/episode_reward", "eval/episode_speed_toward", "eval/episode_feet_down",
                "eval/episode_r/goal", "eval/episode_r/air", "eval/episode_r/lift", "eval/episode_r/sched", "eval/episode_act_abs_max",
                "eval/avg_episode_length"]
        s = " ".join(f"{k.split('/',1)[1]}={float(metrics[k]):.3f}" for k in keys if k in metrics)
        print(f"[{time.time()-t0:7.0f}s] steps={step:>11,d} {s}", flush=True)

    def save_params(step, make_policy, params):
        with open(os.path.join(a.out, "params.pkl"), "wb") as f:
            pickle.dump(jax.device_get(params), f)
        with open(os.path.join(a.out, f"params_{step}.pkl"), "wb") as f:
            pickle.dump(jax.device_get(params), f)

    make_inference_fn, params, _ = ppo.train(
        environment=env, network_factory=make_networks(init_noise_std=a.init_noise_std), progress_fn=progress,
        policy_params_fn=save_params, **kw)
    with open(os.path.join(a.out, "params.pkl"), "wb") as f:
        pickle.dump(jax.device_get(params), f)
    with open(os.path.join(a.out, "env_cfg.json"), "w") as f:
        json.dump(cfg, f)
    print("done. saved", os.path.join(a.out, "params.pkl"))


if __name__ == "__main__":
    main()