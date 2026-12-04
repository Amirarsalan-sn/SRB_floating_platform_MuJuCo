import os
import numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))

ALLOC = np.array([
    (0, -1, 0, 0, 0,  1), (0,  1, 0, 0, 0, -1),
    (-1, 0, 0, 0, 0,  1), (1,  0, 0, 0, 0, -1),
    (0,  1, 0, 0, 0,  1), (0, -1, 0, 0, 0, -1),
    (1,  0, 0, 0, 0,  1), (-1, 0, 0, 0, 0, -1)], float)
RW_GAIN = 0.525
THR_POS = np.array([(-0.23758788, 0.02269813), (-0.23758788, -0.02269813),
                    (0.02269813, 0.23758788), (-0.02269813, 0.23758788),
                    (0.23758788, -0.02269813), (0.23758788, 0.02269813),
                    (-0.02269813, -0.23758788), (0.02269813, -0.23758788)])
THR_DIR = np.array([(0, 1), (0, -1), (1, 0), (-1, 0), (0, -1), (0, 1), (-1, 0), (1, 0)], float)
THR_FORCE_DIR = -THR_DIR

ARM_JOINTS = ["left_sh", "left_el", "right_sh", "right_el"]


class CaptureEnv(gym.Env):
    F_THR = 5.0
    SUB, MAX_STEPS = 25, 1000
    V_TOL, W_TOL, HOLD_STEPS, F_LIM = 0.02, 0.05, 20, 400

    def __init__(self, difficulty=1.0, seed=None, xml_path=None):
        xml_path = xml_path or os.path.join(HERE, "capture.xml")
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.pid = self.m.body("platform").id
        self.tgeom = self.m.geom("tgeom").id
        qa = lambda n: self.m.joint(n).qposadr[0]
        va = lambda n: self.m.joint(n).dofadr[0]
        self.p_q, self.p_v = [qa("px"), qa("py")], [va("px"), va("py")]
        self.yaw_q, self.yaw_v = qa("pyaw"), va("pyaw")
        self.t_q, self.t_v = [qa("tx"), qa("ty")], [va("tx"), va("ty")]
        self.tyaw_q, self.tyaw_v = qa("tyaw"), va("tyaw")
        self.arm_q = [qa(n) for n in ARM_JOINTS]
        self.arm_v = [va(n) for n in ARM_JOINTS]
        self.rw_v = va("rw")
        self.qlo = self.m.actuator_ctrlrange[:4, 0].copy()
        self.qhi = self.m.actuator_ctrlrange[:4, 1].copy()
        self.q_init = np.array([0.0, -0.4, 0.0, 0.4])
        self.difficulty = difficulty
        self.action_space = spaces.Box(-1, 1, (7,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (24,), np.float32)
        self.rng = np.random.default_rng(seed)

        self.left_b = {self.m.body("left_l1").id, self.m.body("left_l2").id}
        self.right_b = {self.m.body("right_l1").id, self.m.body("right_l2").id}

        self.tip_ids = [self.m.site("left_tip").id, self.m.site("right_tip").id]

        self.left_l2 = self.m.body("left_l2").id
        self.right_l2 = self.m.body("right_l2").id
        self.TIP_R = 0.28  # only the last 12 cm of the forearm counts as "tip"

        self.cl = self.cr = False

    def _rot(self, a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s], [s, c]])

    def _state(self):
        d = self.d
        return (d.qpos[self.p_q].copy(), d.qvel[self.p_v].copy(), d.qpos[self.yaw_q], d.qvel[self.yaw_v],
                d.qpos[self.t_q].copy(), d.qvel[self.t_v].copy(), d.qpos[self.tyaw_q], d.qvel[self.tyaw_v])

    def _obs(self):
        p, v, yaw, w, tp, tv, tyaw, tw = self._state()
        R = self._rot(yaw).T
        tips = self._tip_pos()
        o = np.concatenate([R @ (tp - p), R @ (tv - v), [np.sin(tyaw - yaw), np.cos(tyaw - yaw), tw - w],
                            R @ v, [w], self.d.qpos[self.arm_q], self.d.qvel[self.arm_v],
                            R @ (tp - tips[0]), R @ (tp - tips[1]),
                            [float(self.cl), float(self.cr)]])
        return o.astype(np.float32)

    def _tip_pos(self):
        return [self.d.site_xpos[i][:2].copy() for i in self.tip_ids]

    def _contact_force(self):
        f, L, R, buf = 0.0, False, False, np.zeros(6)
        tipL = self.d.site_xpos[self.tip_ids[0]][:2]
        tipR = self.d.site_xpos[self.tip_ids[1]][:2]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.tgeom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.tgeom else c.geom1
                b = self.m.geom_bodyid[other]
                mujoco.mj_contactForce(self.m, self.d, i, buf)
                f += abs(buf[0])
                if b == self.left_l2 and np.linalg.norm(c.pos[:2] - tipL) < self.TIP_R:
                    L = True
                if b == self.right_l2 and np.linalg.norm(c.pos[:2] - tipR) < self.TIP_R:
                    R = True
        return f, L, R

    def _rel_kin(self):
        p, v, yaw, w, tp, tv, tyaw, tw = self._state()
        r = tp - p
        v_rel = tv - v - w * np.array([-r[1], r[0]])  # subtract omega x r
        return v_rel, tw - w

    def set_difficulty(self, k):
        self.difficulty = float(k)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        r, k = self.rng, self.difficulty
        ang, dist = r.uniform(-0.5, 0.5), r.uniform(3.0, 4.0)
        self.d.qpos[self.t_q] = dist * np.array([np.cos(ang), np.sin(ang)])
        self.d.qpos[self.tyaw_q] = r.uniform(-np.pi, np.pi)
        self.d.qvel[self.t_v] = k * r.uniform(-0.1, 0.1, 2)
        self.d.qvel[self.tyaw_v] = k * r.uniform(-0.2, 0.2)
        self.d.qpos[self.arm_q] = self.q_init
        self.d.ctrl[:4] = self.q_init
        mujoco.mj_forward(self.m, self.d)
        self.t = self.hold = 0
        self.peak = 0.0
        self.contact = False
        self.cl = self.cr = False
        self.first_contact_speed = None
        self.prev_a = np.zeros(7)
        self.p0 = self.d.qpos[self.p_q].copy(); self.yaw0 = self.d.qpos[self.yaw_q]
        self.prev_dist = np.linalg.norm(self.d.qpos[self.t_q] - self.p0)

        tgt = self.d.qpos[self.t_q]
        self.prev_tip = np.array([np.linalg.norm(t - tgt) for t in self._tip_pos()])

        self.arm_cmd = self.q_init.copy()

        return self._obs(), {}

    def step(self, a):
        a = np.clip(a, -1, 1)
        #self.d.ctrl[:4] = self.qlo + (a[3:] + 1) / 2 * (self.qhi - self.qlo)
        tgt = self.qlo + (a[3:] + 1) / 2 * (self.qhi - self.qlo)
        self.arm_cmd = 0.8 * self.arm_cmd + 0.20 * tgt
        self.d.ctrl[:4] = self.arm_cmd
        thrust = np.clip(ALLOC @ np.array([a[0], a[1], 0, 0, 0, a[2]]), 0, 1)
        self.d.ctrl[4] = 0.05 * np.clip(RW_GAIN * a[2], -1, 1)
        f_body = THR_FORCE_DIR * (thrust * self.F_THR)[:, None]
        tau = np.sum(THR_POS[:, 0] * f_body[:, 1] - THR_POS[:, 1] * f_body[:, 0])
        yaw = self.d.qpos[self.yaw_q]
        self.d.xfrc_applied[self.pid, :2] = self._rot(yaw) @ f_body.sum(0)
        self.d.xfrc_applied[self.pid, 5] = tau

        step_peak = 0.0
        for _ in range(self.SUB):
            mujoco.mj_step(self.m, self.d)
            f, L, R = self._contact_force()
            step_peak = max(step_peak, f);
            self.cl, self.cr = L, R
        self.contact = self.cl or self.cr
        self.t += 1
        self.peak = max(self.peak, step_peak)

        p, v, yaw, w, tp, tv, tyaw, tw = self._state()
        dist = np.linalg.norm(tp - p)
        v_rel, rel_w_signed = self._rel_kin()
        rel_v, rel_w = np.linalg.norm(v_rel), abs(rel_w_signed)

        if self.contact and self.first_contact_speed is None:
            self.first_contact_speed = rel_v
        calm = self.cl and self.cr and rel_v < self.V_TOL and rel_w < self.W_TOL
        self.hold = self.hold + 1 if calm else 0
        success = self.hold >= self.HOLD_STEPS
        too_hard, lost = step_peak > self.F_LIM, dist > 10.0
        dt = self.SUB * self.m.opt.timestep

        r = tp - p  # platform -> cube, world frame
        theta = np.arctan2(r[1], r[0]) - yaw  # bearing of the cube relative to the platform's front
        bearing = (theta + np.pi) % (2 * np.pi) - np.pi  # wrapped to [-pi, pi], for logging
        face_pen = 0.05 * (1.0 - np.cos(theta))  # 0 when facing, 2 when facing away

        tips = self._tip_pos()
        d = np.array([np.linalg.norm(t - tp) for t in tips])
        x = (self.prev_tip - d) / dt
        x = np.clip(x, -1.0, 1.0) # with this new reward is this needed?
        vstar = np.clip(0.3 * d, 0.05, 0.5)
        #r_tip = np.mean(x - x ** 2 / (2 * vstar))
        #r_tip = np.clip(np.mean(10*(-(x - vstar)**2 + 0.1)), -2, 2)
        r_tip = -np.mean(np.clip(np.abs(x - vstar), 0, 2))

        g = np.clip(1.0 - (d.mean() - 0.5) /0.7 , 0.0, 1.0)
        tt = np.linalg.norm(tips[0] - tips[1])
        td_pen = 0.05 * max(0.0, 1.0 - tt / 0.2)

        rew = 0
        motion_rew = 4 * dt * (2*r_tip -0.5 * g * rel_v - 2.0 * g * rel_w) - 3 * face_pen -2*td_pen
        if self.contact:
            fq = np.clip(1.0 - step_peak / self.F_LIM, 0.05, 1.0)
            hold = 2 + 3 * fq
            if self.cl and self.cr: hold += 4 + 7 * fq
            calm_w = float(np.exp(-rel_v / 0.05 - rel_w / 0.1))
            rew = hold * (0.3 + 0.7 * calm_w)  # rew =, not +=; no negative terms in contact
        else:
            rew += motion_rew
        if success:
            rem = self.MAX_STEPS - self.t
            rew += 20 + 0.9 * 16.0 * min(rem, 200)
        if too_hard: rew -= 100
        self.prev_tip = d
        term = success or too_hard or lost
        trunc = self.t >= self.MAX_STEPS
        info = dict(success=success, time=self.t * dt, peak_force=self.peak,
                    contact_speed=self.first_contact_speed,
                    push=np.linalg.norm(p - self.p0), rot=abs(yaw - self.yaw0),
                    final_rel_v=rel_v, final_rel_w=rel_w, rel_appraoch_clip_mean=float(np.mean(x)), bearing=bearing,
                    d=float(np.mean(d)), d3=float(np.mean(0.3*d)), dist=float(dist))
        return self._obs(), float(rew), term, trunc, info