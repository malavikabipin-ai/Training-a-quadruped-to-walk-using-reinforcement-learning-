"""Watch or evaluate a trained policy.

  python -m sesame_gpu.play --params runs/gpu1/params.pkl            # interactive viewer
  python -m sesame_gpu.play --params runs/gpu1/params.pkl --eval 64  # numbers only (no window)

The rollout runs through the SAME jitted env used in training (so observations and
rewards are identical), and the viewer just mirrors its joint state into a normal MuJoCo window.
"""
import os
# The viewer simulates ONE robot: do not let JAX reserve most of the GPU (that starves Warp)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import argparse, json, pickle, time

import jax, jax.numpy as jnp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from sesame_gpu.sesame_env import SesameWalk
from sesame_gpu.train import make_networks


def load_policy(env, path, deterministic=True):
    with open(path, "rb") as f:
        params = pickle.load(f)
    if os.path.exists(os.path.join(os.path.dirname(path), "algo.txt")):      # a SAC run (see train_sac.py)
        from brax.training.agents.sac import networks as sac_networks
        from sesame_gpu.train_sac import make_sac_net_factory
        net = make_sac_net_factory()(env.observation_size["state"][0], env.action_size,
                                     preprocess_observations_fn=running_statistics.normalize)
        sac_infer = sac_networks.make_inference_fn(net)(params, deterministic=deterministic)
        return jax.jit(lambda obs, key: sac_infer(obs["state"], key))
    net = make_networks()(env.observation_size, env.action_size,
                          preprocess_observations_fn=running_statistics.normalize)
    infer = ppo_networks.make_inference_fn(net)(params, deterministic=deterministic)
    return jax.jit(infer)


# ---- servo mapping for --serial -------------------------------------------------------------
# The simulator joint angles are absolute servo angles: at the standing pose they are
# R1 135, R2 45, L1 45, L2 135, R4 0, R3 180, L3 0, L4 180 degrees, the same as on the real robot,
# so angle sent = degrees(joint angle), no offset. Only the ORDER differs:
#   policy order:  R1 L1 R2 L2 R3 L3 R4 L4
#   ESP index:     R1=0 R2=1 L1=2 L2=3 R4=4 R3=5 L3=6 L4=7 (GPIO 1 2 4 6 8 10 13 14)
SEND_FROM_SLOT = np.array([0, 2, 1, 3, 6, 4, 5, 7])   # ESP index i is taken from policy slot SEND_FROM_SLOT[i]
SERVO_DIR = np.ones(8)                                # set an entry to -1 only if a servo turns the wrong way
SERVO_MIN_DEG, SERVO_MAX_DEG = 0, 180                 # hard limits sent to the servos


def servo_line(q, default_q):
    """q: 8 joint targets in policy order (radians) -> 'a,b,c,d,e,f,g,h' in ESP order."""
    dq = np.degrees(np.asarray(q) - np.asarray(default_q))
    deg = np.degrees(np.asarray(default_q)) + SERVO_DIR * dq
    deg = np.clip(np.round(deg), SERVO_MIN_DEG, SERVO_MAX_DEG).astype(int)[SEND_FROM_SLOT]
    return ",".join(str(int(v)) for v in deg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--params", required=True)
    p.add_argument("--eval", type=int, default=0, help="run N parallel episodes and print stats")
    p.add_argument("--slowdown", type=float, default=2.0)
    p.add_argument("--no-randomize", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochastic", action="store_true", help="sample actions with noise, as training does")
    p.add_argument("--obs-noise", action="store_true", help="add the training sensor noise")
    p.add_argument("--serial", default=None, help="serial port to send servo angles to, e.g. /dev/ttyUSB0 (or 'print' to only print them)")
    p.add_argument("--stand", action="store_true", help="with --serial: send the standing pose once and exit (first hardware test)")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--send-every", type=int, default=1, help="send every n-th control step (simulation runs at 50 Hz)")
    a = p.parse_args()
    cfg_path = os.path.join(os.path.dirname(a.params), "env_cfg.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    cfg["randomize"] = False if a.no_randomize or not a.eval else cfg.get("randomize", True)
    cfg["obs_noise"] = bool(a.obs_noise)
    cfg["naconmax"] = 16 * max(a.eval, 1)   # Warp: contact buffer is shared by the whole batch
    env = SesameWalk(**cfg)
    policy = load_policy(env, a.params, deterministic=not a.stochastic)
    rng = jax.random.PRNGKey(a.seed)

    if a.eval:
        n = a.eval
        reset = jax.jit(jax.vmap(env.reset)); step = jax.jit(jax.vmap(env.step))
        vpol = jax.vmap(policy, in_axes=(0, None))
        st = reset(jax.random.split(rng, n))
        alive = np.ones(n); dist0 = np.array(jnp.linalg.norm(st.info["goal"], axis=-1))
        sp = []; goals = np.zeros(n); fd = []
        for t in range(500):
            rng, k = jax.random.split(rng)
            act, _ = vpol(st.obs, k)
            st = step(st, act)
            alive *= (1 - np.array(st.done)); sp.append(np.array(st.metrics["speed_toward"]) * alive)
            goals += np.array(st.metrics["r/goal"]) * alive; fd.append(np.array(st.metrics["feet_down"]))
        print(f"survived 10 s: {alive.mean()*100:.0f}%   mean speed toward goal: "
              f"{np.sum(sp)/max(alive.sum()*500,1)*100:.2f} cm/s   goals reached/episode: {goals.mean():.2f}   "
              f"mean feet down: {np.mean(fd):.2f}")
        return

    import mujoco, mujoco.viewer
    ser = None
    if a.serial and a.serial != "print":
        import serial          # pip install pyserial
        ser = serial.Serial(); ser.port = a.serial; ser.baudrate = a.baud; ser.timeout = 0.01
        ser.dtr = False; ser.rts = False   # do not pulse reset when opening (ESP32-S2 native USB)
        ser.open()
        time.sleep(1.0)
    default_q = np.array(env.default_q)
    if a.stand:
        line = servo_line(default_q, default_q)
        print("standing pose:", line, flush=True)
        if ser is not None:
            ser.write((line + "\n").encode()); time.sleep(0.5); ser.close()
        return
    here = os.path.dirname(os.path.abspath(__file__))
    viz = os.path.join(here, "sesame_viz.xml")   # full robot with your STL meshes
    m = mujoco.MjModel.from_xml_path(viz if os.path.exists(viz) else os.path.join(here, "sesame_mjx.xml"))
    d = mujoco.MjData(m)
    print("compiling the simulator (1-3 minutes on CPU, the window stays grey until it is done)...", flush=True)
    reset = jax.jit(env.reset); step = jax.jit(env.step)
    st = reset(rng)
    d.qpos[:] = np.array(st.pipeline_state.qpos)
    mujoco.mj_forward(m, d)
    print("reset done; compiling first step...", flush=True)
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 0.45      # the robot is only ~8 cm long: start close
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        viewer.cam.lookat[:] = d.qpos[0:3]
        viewer.sync()
        n = 0
        while viewer.is_running():
            t0 = time.time()
            rng, k = jax.random.split(rng)
            act, _ = policy(st.obs, k)
            st = step(st, act)
            if n == 0:
                print("running - you should see the robot now", flush=True)
            n += 1
            if a.serial and n % a.send_every == 0:
                # servo targets in the policy's joint order (see ACT_ORDER in sesame_env.py)
                q = np.array(jnp.clip(env.default_q + st.info["offset"], env.ctrl_lo, env.ctrl_hi))
                line = servo_line(q, default_q)
                if ser is not None:
                    ser.write((line + "\n").encode())
                else:
                    print(line, flush=True)
            if float(st.done) > 0.5:
                rng, k = jax.random.split(rng); st = reset(k)
            d.qpos[:] = np.array(st.pipeline_state.qpos)
            d.mocap_pos[0] = [float(st.info["goal"][0]), float(st.info["goal"][1]), 0.035]
            mujoco.mj_forward(m, d)
            viewer.cam.lookat[:] = d.qpos[0:3]   # follow the robot
            viewer.sync()
            time.sleep(max(0.0, env.dt * a.slowdown - (time.time() - t0)))


if __name__ == "__main__":
    main()