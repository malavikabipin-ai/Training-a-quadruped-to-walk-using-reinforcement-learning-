"""Sesame quadruped: batched GPU environment (MJX + Brax interface).

Design (taken from how the 8-DoF projects get robots to walk):
  * Actions are small, SMOOTH-BY-CONSTRUCTION offsets from the default standing pose
    (leaky integrator), so servos cannot pin at +-1 or buzz.
  * Reward is dominated by velocity-toward-goal tracking; regularisers are small.
  * One feet-air-time term shapes stepping; no clock, no gait trajectory.
  * Asymmetric actor-critic: the critic sees privileged state, the actor only sees
    what the hardware has (IMU, goal, commanded targets, past actions).
  * Reward stays NON-NEGATIVE: (alive + task) * exp(-penalty), so surviving is never
    worse than falling (the bug that made the old runs buzz and fall).
"""
import os
from typing import Any, Dict

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sesame_mjx.xml")

# Foot order used everywhere: FR, FL, RR, RL
FOOT_GEOMS = ["r3_foot", "l3_foot", "r4_foot", "l4_foot"]
HIP_ACTS = ["R1_servo", "L1_servo", "R2_servo", "L2_servo"]   # FR FL RR RL (hips)
KNEE_ACTS = ["R3_servo", "L3_servo", "R4_servo", "L4_servo"]  # FR FL RR RL (knees)
ACT_ORDER = HIP_ACTS + KNEE_ACTS   # policy action order (hips then knees, FR FL RR RL)

DEFAULT_CFG = dict(
    ctrl_dt=0.02,
    sim_dt=0.004,            # physics step; 5 substeps per control step
    action_decay=0.92,       # leaky integrator: offset_t+1 = decay*offset_t + scale*a
    action_scale=0.07,       # rad per step (max offset ~ scale/(1-decay) = 0.875 rad)
    target_speed=0.06,       # m/s toward goal (about 0.7 body lengths per second)
    goal_min=0.30, goal_max=0.80, goal_reach=0.06,
    episode_length=1000,
    tilt_terminate=0.5,      # terminate if body-z.world-z < this (about 60 deg)
    min_height=0.030,
    air_threshold=0.04,      # s of swing before a touchdown starts to pay
    contact_h=0.0025,        # foot counted as in contact below this clearance (m)
    pen_scale=4.0,
    gait_schedule=False,     # trot schedule: diagonal pairs alternate (FR+RL / FL+RR) (implies phase_clock)
    w_sched=2.0,
    gait_pattern='trot',     # 'trot' (diagonal pairs) or 'crawl' (one foot at a time: FR, RL, FL, RR)
    lat_scale=0.05, yaw_sigma=0.6, p_ang=0.0,   # straightness: sideways-speed scale (m/s), heading tolerance (rad), body angular-velocity penalty
    stance_pen=0.3,          # crawl: penalty weight on the planted feet being lifted (lower = looser clock)
    w_stride=0.0, stride_rad=0.3,   # reward for swing hip going forward / stance hips back (bigger steps)
    lift_full=0.008,         # foot clearance (m) that earns full lift credit; raise for higher steps
    phase_clock=False,       # optional: give the policy a sin/cos clock so it can make a rhythm on its own
    gait_freq=2.0,           # Hz of that clock
    w_amp=0.0, amp_hip=0.5, amp_knee=0.5,   # swing leg: hip forward AND knee lift (rad) should both reach these angles (needs gait_schedule)
    w_alt=0.0,                              # front legs must alternate: right front steps, then left front, then right front... (+1 per alternating step, -0.5 for the same front leg twice)
    w_fback=0.0, fback_ref=0.012,           # front hips: after touchdown, the planted front foot's hip should sweep BACK (rad/step, paid while the foot is on the ground and the body moves toward the goal)
    w_hip=0.0, act_hip=0.02,                # reward for keeping all 4 HIP joints swinging: smoothed hip speed (rad/step, ~1 s average) should reach act_hip
    w_fmore=0.0,                            # bonus while walking when the front legs (hips+knees) move MORE than the rear legs
    shape_gate=0.0,                         # 0..1: stride / min-angle / step-length / all-joints bonuses pay in proportion to real forward speed (stops wiggling in place)
    w_weak=0.0,                             # negative reward for legs that barely step or only take short steps (one or two legs doing the walking)
    w_all=0.0, act_min=0.012,               # reward for keeping ALL 8 joints active: each joint's smoothed speed (rad/step, ~1 s average) should reach act_min
    w_rear=0.0,                             # small negative reward while walking if the rear legs move (hip+knee) more than the front legs
    w_front=0.0,                            # front legs: reward their hip reaching forward while swinging, only while the body is moving toward the goal
    yaw_gate=0.0,                           # 0..1: the heading reward only pays in proportion to the (smoothed) speed toward the goal
    head_gate=0.0,                          # 0..1: progress toward the goal only pays in proportion to facing it (1 = fully gated)
    w_fall=0.0,                             # one-time negative reward when the episode ends by falling
    w_nop=0.0, nop_frac=0.5,                # per-step negative reward while the goal is far and the smoothed speed toward it is below nop_frac*target_speed
    w_short=0.0, short_len=0.01,            # negative reward at touchdown for steps shorter than short_len (m), only while roughly facing the goal
    w_step=0.0, step_ref=0.02,              # reward at touchdown for how far the foot travelled forward (body frame, m) during the swing
    impl='jax',              # 'jax' (MJX) or 'warp' (MuJoCo Warp)
    njmax=96, naconmax=20,   # per-env constraint/contact buffers (robot never needs more)
    randomize=True,
    obs_noise=True,
    # reward weights
    w_alive=0.1, w_vel=1.0, w_yaw=0.2, w_prog=1.5, w_air=1.0, w_lift=1.0, lift_gate=0.6, w_goal=2.0,
    # penalty weights (inside exp(-pen/pen_scale))
    p_hold=3.0, p_tilt=2.0, p_lat=0.3, p_slip=1.0, p_rate=0.05, p_pose=0.05, p_torque=0.02, p_height=20.0,
)


def _rot_inv(q, v):
    """Rotate world vector v into the frame of quaternion q (wxyz)."""
    w, x, y, z = q
    # R^T v via conjugate rotation
    qv = jnp.array([-x, -y, -z])
    t = 2.0 * jnp.cross(qv, v)
    return v + w * t + jnp.cross(qv, t)


def _rot(q, v):
    w, x, y, z = q
    qv = jnp.array([x, y, z])
    t = 2.0 * jnp.cross(qv, v)
    return v + w * t + jnp.cross(qv, t)


def _yaw(q):
    w, x, y, z = q
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class SesameWalk(Env):
    def __init__(self, **overrides):
        self.cfg = {**DEFAULT_CFG, **overrides}
        c = self.cfg
        if c["gait_schedule"]:
            c["phase_clock"] = True
        m = mujoco.MjModel.from_xml_path(XML_PATH)
        m.opt.timestep = c["sim_dt"]
        self._m = m
        self.n_sub = int(round(c["ctrl_dt"] / c["sim_dt"]))
        self.mx = mjx.put_model(m, impl=c["impl"])

        name2act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
        self.act_idx = np.array([name2act[n] for n in ACT_ORDER])           # policy slot -> ctrl index
        jid = m.actuator_trnid[self.act_idx, 0]
        self.qadr = m.jnt_qposadr[jid]
        self.dadr = m.jnt_dofadr[jid]
        self.default_q = jnp.array(m.qpos0[self.qadr])
        self.ctrl_lo = jnp.array(m.actuator_ctrlrange[self.act_idx, 0])
        self.ctrl_hi = jnp.array(m.actuator_ctrlrange[self.act_idx, 1])
        self.foot_gid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS])
        self.foot_r = float(m.geom_size[self.foot_gid[0], 0])
        self.base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.signs = jnp.array(self._find_signs(m))
        self.n_act = 8
        self._obs_dim = 3 + 3 + 8 + 8 + 8 + 3 + (2 if c["phase_clock"] else 0)
        self._priv_dim = self._obs_dim + 3 + 4 + 4 + 8 + 8 + 3
        self.pair_a = jnp.array([0, 3])   # FR + RL
        self.pair_b = jnp.array([1, 2])   # FL + RR
        # stand height of base with feet on the ground
        self.stand_z = float(self._stand_height(m))

    # ---- model introspection -------------------------------------------------
    def _find_signs(self, m):
        """Sign per joint so that +action = hip swings foot FORWARD (+x), knee LIFTS foot (+z)."""
        d = mujoco.MjData(m)
        signs = np.ones(8)
        for slot in range(8):
            qa = self.qadr[slot]
            leg = slot % 4
            fg = self.foot_gid[leg]
            def foot(dq):
                d.qpos[:] = m.qpos0
                d.qpos[2] = 0.049
                d.qpos[qa] = m.qpos0[qa] + dq
                mujoco.mj_kinematics(m, d)
                return d.geom_xpos[fg] - d.xpos[self.base_bid]
            dp = foot(0.05) - foot(-0.05)
            if slot < 4:
                signs[slot] = 1.0 if dp[0] >= 0 else -1.0
            else:
                # knees start at a joint limit (foot lowest point), so dz is ~0 there.
                # +action = move INTO the joint range (flexion), which lifts the foot.
                q0 = m.qpos0[qa]
                lo, hi = float(self.ctrl_lo[slot]), float(self.ctrl_hi[slot])
                signs[slot] = 1.0 if (hi - q0) > (q0 - lo) else -1.0
        return signs

    def _stand_height(self, m):
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        lowest = min(d.geom_xpos[g][2] - self.foot_r for g in self.foot_gid)
        return d.qpos[2] - lowest

    # ---- Brax Env interface ----------------------------------------------------
    @property
    def observation_size(self):
        return {"state": (self._obs_dim,), "privileged_state": (self._priv_dim,)}

    @property
    def action_size(self):
        return self.n_act

    @property
    def dt(self):
        return self.cfg["ctrl_dt"]

    @property
    def backend(self):
        return "mjx"

    # ---- helpers -----------------------------------------------------------------
    def _sample_goal(self, rng, origin_xy):
        r1, r2 = jax.random.split(rng)
        ang = jax.random.uniform(r1, (), minval=-jnp.pi, maxval=jnp.pi)
        dist = jax.random.uniform(r2, (), minval=self.cfg["goal_min"], maxval=self.cfg["goal_max"])
        return origin_xy + dist * jnp.array([jnp.cos(ang), jnp.sin(ang)])

    def _model(self, info):
        """Per-env physics randomisation (friction, servo gain, mass)."""
        if not self.cfg["randomize"]:
            return self.mx
        mx = self.mx
        kp = mx.actuator_gainprm[:, 0] * info["kp_scale"]
        gain = mx.actuator_gainprm.at[:, 0].set(kp)
        bias = mx.actuator_biasprm.at[:, 1].set(-kp)
        return mx.replace(
            geom_friction=mx.geom_friction * info["fric_scale"],
            actuator_gainprm=gain, actuator_biasprm=bias,
            body_mass=mx.body_mass * info["mass_scale"],
            body_inertia=mx.body_inertia * info["mass_scale"],
        )

    def _feet(self, data):
        pos = data.geom_xpos[self.foot_gid]                 # (4,3)
        return pos

    def _obs(self, data, info, rng):
        q = data.qpos[3:7]
        grav = _rot_inv(q, jnp.array([0.0, 0.0, -1.0]))
        gyro = data.qvel[3:6]                                 # local-frame angular velocity
        goal = info["goal"]
        gv_w = jnp.array([goal[0] - data.qpos[0], goal[1] - data.qpos[1], 0.0])
        gv_b = _rot_inv(q, gv_w)
        dist = jnp.linalg.norm(gv_w[:2])
        gdir = gv_b[:2] / (jnp.linalg.norm(gv_b[:2]) + 1e-6)
        goal_obs = jnp.array([gdir[0], gdir[1], jnp.clip(dist, 0.0, 1.0)])
        if self.cfg["obs_noise"]:
            k1, k2 = jax.random.split(rng)
            grav = grav + 0.03 * jax.random.normal(k1, (3,))
            gyro = gyro + 0.05 * jax.random.normal(k2, (3,))
        off = info["offset"]
        parts = [grav, gyro * 0.25, off, info["last_act"], info["last_last_act"], goal_obs]
        if self.cfg["phase_clock"]:
            parts.append(jnp.array([jnp.sin(info["phase"]), jnp.cos(info["phase"])]))
        state = jnp.concatenate(parts)
        vel_b = _rot_inv(q, data.qvel[0:3])
        feet = self._feet(data)
        contact = (feet[:, 2] - self.foot_r < self.cfg["contact_h"]).astype(jnp.float32)
        priv = jnp.concatenate([
            state, vel_b, contact, jnp.clip(feet[:, 2] - self.foot_r, 0.0, 0.05) * 20.0,
            data.qpos[self.qadr] - self.default_q, data.qvel[self.dadr] * 0.1,
            data.qpos[0:3] * jnp.array([0.0, 0.0, 10.0])])
        return {"state": state, "privileged_state": priv}

    # ---- reset -------------------------------------------------------------------
    def reset(self, rng: jax.Array) -> State:
        rng, r_yaw, r_goal, r_q, r_f, r_k, r_m, r_obs = jax.random.split(rng, 8)
        yaw = jax.random.uniform(r_yaw, (), minval=-jnp.pi, maxval=jnp.pi)
        quat = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])
        qpos = jnp.array(self._m.qpos0)
        qpos = qpos.at[0:2].set(0.0).at[2].set(self.stand_z + 0.004).at[3:7].set(quat)
        noise = 0.05 * jax.random.normal(r_q, (8,))
        qpos = qpos.at[self.qadr].set(jnp.clip(self.default_q + noise, self.ctrl_lo, self.ctrl_hi))
        data = mjx.make_data(self._m, impl=self.cfg["impl"], naconmax=self.cfg["naconmax"], njmax=self.cfg["njmax"])
        ctrl0 = jnp.zeros(self._m.nu).at[self.act_idx].set(qpos[self.qadr])
        data = data.replace(qpos=qpos, ctrl=ctrl0)
        info = {
            "rng": rng,
            "goal": self._sample_goal(r_goal, jnp.zeros(2)),
            "offset": jnp.zeros(8), "last_act": jnp.zeros(8), "last_last_act": jnp.zeros(8),
            "phase": jax.random.uniform(r_obs, (), minval=0.0, maxval=2.0 * jnp.pi),
            "air_time": jnp.zeros(4), "last_contact": jnp.ones(4), "lift_x": jnp.zeros(4), "v_ema": jnp.asarray(self.cfg["target_speed"], jnp.float32), "last_front": jnp.asarray(-1.0, jnp.float32), "j_act": jnp.zeros(8), "leg_step": jnp.full(4, 2.2 * self.cfg["step_ref"]),
            "kp_scale": jnp.where(self.cfg["randomize"], jax.random.uniform(r_k, (), minval=0.8, maxval=1.2), 1.0),
            "fric_scale": jnp.where(self.cfg["randomize"], jax.random.uniform(r_f, (), minval=0.6, maxval=1.4), 1.0),
            "mass_scale": jnp.where(self.cfg["randomize"], jax.random.uniform(r_m, (), minval=0.85, maxval=1.15), 1.0),
        }
        data = mjx.forward(self._model(info), data)
        obs = self._obs(data, info, r_obs)
        metrics = {k: jnp.zeros(()) for k in (
            "r/vel", "r/amp", "r/step", "step_len", "r/front", "r/alt", "r/hip", "r/fback", "r/fmore", "r/all", "neg/weak", "neg/rear", "neg/nop", "neg/short", "neg/fall", "r/prog", "r/lift", "r/sched", "r/stride", "r/yaw", "r/air", "r/goal", "pen", "speed_toward", "dist", "tilt",
            "feet_down", "air_time_mean", "act_abs_max",
            "pen/tilt", "pen/lat", "pen/slip", "pen/hold", "pen/rate", "pen/ang", "pen/pose", "pen/torque", "pen/height")}
        return State(data, obs, jnp.zeros(()), jnp.zeros(()), metrics, info)

    # ---- step --------------------------------------------------------------------
    def step(self, state: State, action: jax.Array) -> State:
        c = self.cfg
        info = dict(state.info)
        rng, r_obs, r_gl = jax.random.split(info["rng"], 3)
        data = state.pipeline_state
        action = jnp.clip(action, -1.0, 1.0)

        # smooth-by-construction action: leaky integration of signed increments
        offset = c["action_decay"] * info["offset"] + c["action_scale"] * self.signs * action
        target = jnp.clip(self.default_q + offset, self.ctrl_lo, self.ctrl_hi)
        offset = target - self.default_q
        ctrl = jnp.zeros(self._m.nu).at[self.act_idx].set(target)

        mx = self._model(info)
        feet_prev = self._feet(data)
        data = data.replace(ctrl=ctrl)
        data, _ = jax.lax.scan(lambda d, _: (mjx.step(mx, d), None), data, None, length=self.n_sub)

        q = data.qpos[3:7]
        pos = data.qpos[0:3]
        grav = _rot_inv(q, jnp.array([0.0, 0.0, -1.0]))
        feet = self._feet(data)
        clearance = feet[:, 2] - self.foot_r
        contact = (clearance < c["contact_h"]).astype(jnp.float32)

        # goal geometry
        gv = info["goal"] - pos[:2]
        dist = jnp.linalg.norm(gv)
        gdir_w = gv / (dist + 1e-6)
        vel_xy = data.qvel[0:2]
        v_toward = jnp.dot(vel_xy, gdir_w)
        v_perp = vel_xy[0] * (-gdir_w[1]) + vel_xy[1] * gdir_w[0]
        fwd = _rot(q, jnp.array([1.0, 0.0, 0.0]))[:2]
        fwd = fwd / (jnp.linalg.norm(fwd) + 1e-6)
        cosang = jnp.clip(jnp.dot(fwd, gdir_w), -1.0, 1.0)
        ang_err = jnp.arccos(cosang)

        # feet air time: pay at touchdown for the swing that just ended (linear in its duration)
        first_contact = contact * (1.0 - info["last_contact"])
        swing_len = info["air_time"] * first_contact
        moving_cmd = (dist > c["goal_reach"]).astype(jnp.float32)
        r_air = jnp.clip(jnp.sum(jnp.clip(swing_len - c["air_threshold"], 0.0, 0.25)) * 4.0, 0.0, 1.0) * moving_cmd
        info["air_time"] = jnp.where(contact > 0.5, 0.0, info["air_time"] + c["ctrl_dt"])
        # dense lift reward: pays for ANY foot clearance (full credit at ~9 mm), capped at 1.5 feet-worth,
        # so the policy gets a first hint that lifting a foot is worthwhile
        lift = jnp.clip((clearance - 0.001) / (c["lift_full"] - 0.001), 0.0, 1.0)
        r_lift = jnp.minimum(jnp.sum(lift), 1.5) / 1.5 * moving_cmd
        # trot schedule: the clock says which DIAGONAL PAIR should be swinging
        # (FR+RL while sin(phase)>0, FL+RR while sin(phase)<0). Reward = swing pair lifted,
        # minus stance pair lifted. Standing still pays nothing.
        sn = jnp.sin(info["phase"])
        pair_a = jnp.array([1.0, 0.0, 0.0, 1.0])   # FR, FL, RR, RL
        pair_b = jnp.array([0.0, 1.0, 1.0, 0.0])
        active = (jnp.abs(sn) > 0.3).astype(jnp.float32)
        swing_mask = jnp.where(sn >= 0.0, pair_a, pair_b) * active
        stance_mask = jnp.where(sn >= 0.0, pair_b, pair_a) * active
        r_sched = jnp.clip((jnp.sum(swing_mask * lift) - 0.5 * jnp.sum(stance_mask * lift)) / 2.0, 0.0, 1.0) * moving_cmd
        if c["gait_pattern"] == "crawl":
            # one foot swings at a time; the clock cycles through FR, RL, FL, RR
            ph = jnp.mod(info["phase"], 2.0 * jnp.pi) / (2.0 * jnp.pi) * 4.0
            stage = jnp.floor(ph).astype(jnp.int32)
            frac = ph - jnp.floor(ph)
            active = ((frac > 0.15) & (frac < 0.85)).astype(jnp.float32)
            order = jnp.array([0, 3, 1, 2])   # foot index (FR, FL, RR, RL) swinging in each stage
            swing_mask = jax.nn.one_hot(order[stage], 4) * active
            stance_mask = (1.0 - jax.nn.one_hot(order[stage], 4)) * active
            r_sched = jnp.clip(jnp.sum(swing_mask * lift) - c["stance_pen"] * jnp.sum(stance_mask * lift), 0.0, 1.0) * moving_cmd
        # bigger steps: swing hip reaches forward, stance hips sweep back (hip offsets, sign-corrected)
        fwd_hip = (self.signs * offset)[:4]
        r_stride = jnp.sum(swing_mask * jnp.clip(fwd_hip / c["stride_rad"], 0.0, 1.0) * jnp.clip(lift / 0.5, 0.0, 1.0))   # only counts while the foot is really up
        r_stride = (r_stride + 0.5 * jnp.sum(stance_mask * jnp.clip(-fwd_hip / c["stride_rad"], 0.0, 1.0)) / 2.0) * moving_cmd
        r_stride = jnp.clip(r_stride, 0.0, 1.0)
        # the stepping leg must move BOTH joints to a minimum angle: hip forward by amp_hip and knee lifted by amp_knee
        # (sign-corrected offsets, so +hip = forward, +knee = lifted; order FR FL RR RL like the foot masks)
        so = self.signs * offset
        r_amp = jnp.sum(swing_mask * jnp.clip(so[:4] / c["amp_hip"], 0.0, 1.0) * jnp.clip(so[4:] / c["amp_knee"], 0.0, 1.0)) * moving_cmd
        r_amp = jnp.clip(r_amp, 0.0, 1.0)
        # bigger steps pay more: forward travel of the foot in the body frame between liftoff and touchdown, paid at touchdown
        fx = jax.vmap(lambda v: _rot_inv(q, v))(feet - pos)[:, 0]
        liftoff = (1.0 - contact) * info["last_contact"]
        info["lift_x"] = jnp.where(liftoff > 0.5, fx, info["lift_x"])
        step_len = (fx - info["lift_x"]) * first_contact
        r_step = jnp.clip(jnp.sum(jnp.clip(step_len / c["step_ref"], 0.0, 1.5)), 0.0, 1.5) * moving_cmd
        # front-leg alternation: a real step (not a tap) of the right front foot (index 0) should be followed by one of the left front foot (index 1)
        real = (step_len > 0.5 * c["short_len"]).astype(jnp.float32) * first_contact
        stepR, stepL = real[0], real[1]
        lf = info["last_front"]                                              # -1 none yet, 0 right front last, 1 left front last
        alt = stepR * (lf == 1.0) + stepL * (lf == 0.0)
        rep_ = stepR * (lf == 0.0) + stepL * (lf == 1.0)
        info["last_front"] = jnp.where(stepR > 0.5, 0.0, jnp.where(stepL > 0.5, 1.0, lf))
        r_alt = (alt - 0.5 * rep_) * moving_cmd
        # negative rewards (added after the exp(-pen) shrink, so they are plain subtractions)
        info["v_ema"] = 0.96 * info["v_ema"] + 0.04 * v_toward      # ~0.5 s average, so a rocking jolt cannot hide standing still
        n_nop = c["w_nop"] * moving_cmd * jnp.clip(1.0 - info["v_ema"] / (c["nop_frac"] * c["target_speed"]), 0.0, 1.0)
        fwd_gate = jnp.clip(info["v_ema"] / c["target_speed"], 0.0, 1.0)     # 1 when moving toward the goal at the target speed
        sg = (1.0 - c["shape_gate"]) + c["shape_gate"] * fwd_gate          # shaping bonuses scale with the smoothed speed toward the goal
        r_front = jnp.clip(jnp.sum((swing_mask * jnp.clip(so[:4] / c["amp_hip"], 0.0, 1.0) * jnp.clip(lift / 0.5, 0.0, 1.0))[:2]), 0.0, 1.0) * fwd_gate * moving_cmd   # FR, FL swing hips reach forward while the foot is up
        # keep every joint working: smoothed joint speed (about a 1 s window, one gait cycle) per joint, all 8 must reach act_min.
        # score = half the average, half the WORST joint, so moving 3 joints a lot earns little: the idle joints cap it
        info["j_act"] = 0.98 * info["j_act"] + 0.02 * jnp.abs(offset - info["offset"])
        jc = jnp.clip(info["j_act"] / c["act_min"], 0.0, 1.0)
        r_all = (0.5 * jnp.mean(jc) + 0.5 * jnp.min(jc)) * moving_cmd
        aligned = (ang_err < 0.8).astype(jnp.float32)               # turning in place is allowed to have short steps
        front_amp = jnp.abs(so[0]) + jnp.abs(so[1]) + jnp.abs(so[4]) + jnp.abs(so[5])   # FR, FL hips + knees (rad from the standing pose)
        rear_amp = jnp.abs(so[2]) + jnp.abs(so[3]) + jnp.abs(so[6]) + jnp.abs(so[7])    # RR, RL hips + knees
        jh = jnp.clip(info["j_act"][:4] / c["act_hip"], 0.0, 1.0)          # hip slots 0..3 = R1 L1 R2 L2
        r_hip = (0.5 * jnp.mean(jh) + 0.5 * jnp.min(jh)) * moving_cmd       # half average, half the laziest hip
        d_hip = so[:2] - (info["offset"] * self.signs)[:2]                # front hip change this step (+ = forward)
        r_fback = jnp.clip(jnp.sum(contact[:2] * jnp.clip(-d_hip / c["fback_ref"], 0.0, 1.0)) / 2.0, 0.0, 1.0) * fwd_gate * moving_cmd   # planted front foot: hip sweeps back
        r_fmore = jnp.clip((front_amp - rear_amp) / 0.6, 0.0, 1.0) * fwd_gate * moving_cmd
        n_rear = c["w_rear"] * fwd_gate * moving_cmd * jnp.clip((rear_amp - front_amp) / 0.6, 0.0, 1.0)
        # per-leg step quality: leaky sum (~2 s memory, about one and a half gait cycles) of the forward distance of that leg's touchdowns. A leg that keeps taking
        # steps of about step_ref sits near 1; a leg that does not step, or only shuffles, decays toward 0 and is penalised.
        info["leg_step"] = 0.99 * info["leg_step"] + jnp.clip(step_len, 0.0, 1.5 * c["step_ref"])
        weak = 1.0 - jnp.clip(info["leg_step"] / (2.0 * c["step_ref"]), 0.0, 1.0)
        n_weak = c["w_weak"] * moving_cmd * jnp.mean(weak)
        n_short = c["w_short"] * aligned * moving_cmd * jnp.clip(jnp.sum(first_contact * jnp.clip(1.0 - step_len / c["short_len"], 0.0, 1.0)), 0.0, 2.0)
        # lifting only counts when it comes with real progress (no paying for hovering a foot)
        r_lift = r_lift * (0.0 if c["gait_schedule"] else 1.0) * (c["lift_gate"] + (1.0 - c["lift_gate"]) * jnp.clip(v_toward / c["target_speed"], 0.0, 1.0))
        # holding a foot up for more than ~0.3 s is not a step
        hold = jnp.sum(jnp.clip(info["air_time"] - 0.3, 0.0, 0.7))

        # task terms
        r_vel = jnp.exp(-((v_toward - c["target_speed"]) / 0.04) ** 2)
        r_prog = jnp.clip(v_toward / c["target_speed"], -0.3, 1.0)   # plain linear progress: pays at any speed
        r_yaw = jnp.exp(-(ang_err / c["yaw_sigma"]) ** 2)
        r_prog = jnp.where(r_prog > 0.0, r_prog * ((1.0 - c["head_gate"]) + c["head_gate"] * r_yaw), r_prog)   # forward progress counts most when facing the goal
        r_yaw = r_yaw * ((1.0 - c["yaw_gate"]) + c["yaw_gate"] * fwd_gate)    # facing the goal pays only while actually walking toward it
        reached = dist < c["goal_reach"]
        r_goal = reached.astype(jnp.float32)
        upright = jnp.clip((grav[2] * -1.0 - 0.5) / 0.5, 0.0, 1.0)   # 0 at 60deg tilt, 1 upright

        # penalties
        feet_v = jnp.linalg.norm((feet[:, :2] - feet_prev[:, :2]) / c["ctrl_dt"], axis=-1)
        slip = jnp.sum(feet_v * contact) / 0.1
        tilt = jnp.sum(grav[:2] ** 2)
        lat = jnp.minimum((v_perp / c["lat_scale"]) ** 2, 4.0)
        rate = jnp.sum((action - info["last_act"]) ** 2)
        pose = jnp.sum(offset ** 2)
        ang = jnp.sum(data.qvel[3:6] ** 2)   # body wobble / turning rate
        torque = jnp.sum((data.actuator_force[self.act_idx] / 0.18) ** 2)
        height = (jnp.clip(self.stand_z - 0.006 - pos[2], 0.0, None)) ** 2
        pens = {"pen/tilt": c["p_tilt"] * tilt, "pen/lat": c["p_lat"] * lat, "pen/slip": c["p_slip"] * slip * 0.1,
                "pen/rate": c["p_rate"] * rate, "pen/ang": c["p_ang"] * ang, "pen/pose": c["p_pose"] * pose,
                "pen/torque": c["p_torque"] * torque, "pen/hold": c["p_hold"] * hold, "pen/height": c["p_height"] * height * 100.0}
        pen = sum(pens.values())

        task = c["w_vel"] * r_vel + c["w_prog"] * r_prog + c["w_lift"] * r_lift + c["w_sched"] * r_sched * (1.0 if c["gait_schedule"] else 0.0) + c["w_stride"] * r_stride * sg * (1.0 if c["gait_schedule"] else 0.0) + c["w_amp"] * r_amp * sg * (1.0 if c["gait_schedule"] else 0.0) + c["w_step"] * r_step * sg + c["w_all"] * r_all * sg * (1.0 if c["gait_schedule"] else 0.0) + c["w_alt"] * r_alt * sg + c["w_hip"] * r_hip * sg + c["w_fmore"] * r_fmore * sg + c["w_fback"] * r_fback * sg + c["w_front"] * r_front * (1.0 if c["gait_schedule"] else 0.0) + c["w_yaw"] * r_yaw + c["w_air"] * r_air + c["w_goal"] * r_goal
        reward = (c["w_alive"] + upright * task) * jnp.exp(-pen / c["pen_scale"])

        # goal respawn when reached
        new_goal = self._sample_goal(r_gl, pos[:2])
        info["goal"] = jnp.where(reached, new_goal, info["goal"])

        done = (grav[2] > -c["tilt_terminate"]) | (pos[2] < c["min_height"]) | (pos[2] > 0.15)
        done = done | jnp.any(jnp.isnan(data.qpos))
        n_fall = c["w_fall"] * done.astype(jnp.float32)
        reward = reward - n_nop - n_short - n_fall - n_rear - n_weak
        info["phase"] = (info["phase"] + 2.0 * jnp.pi * c["gait_freq"] * c["ctrl_dt"]) % (2.0 * jnp.pi)
        info.update(rng=rng, offset=offset, last_act=action, last_last_act=info["last_act"],
                    last_contact=contact)
        obs = self._obs(data, info, r_obs)
        metrics = {
            **state.metrics,
            "r/vel": r_vel, "r/amp": r_amp, "r/step": r_step, "step_len": jnp.sum(step_len), "r/front": r_front, "r/alt": r_alt, "r/hip": r_hip, "r/fback": r_fback, "r/fmore": r_fmore, "r/all": r_all, "neg/weak": n_weak, "neg/rear": n_rear, "neg/nop": n_nop, "neg/short": n_short, "neg/fall": n_fall, "r/prog": r_prog, "r/lift": r_lift, "r/sched": r_sched, "r/stride": r_stride, "r/yaw": r_yaw, "r/air": r_air, "r/goal": r_goal, "pen": pen,
            "speed_toward": v_toward, "dist": dist, "tilt": tilt,
            "feet_down": jnp.sum(contact), "air_time_mean": jnp.mean(info["air_time"]),
            "act_abs_max": jnp.max(jnp.abs(action)),
            **pens,
        }
        return State(data, obs, reward.astype(jnp.float32), done.astype(jnp.float32), metrics, info)