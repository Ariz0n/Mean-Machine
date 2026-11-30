# Среда обучения ходьбы Go1 (MJX на GPU, Brax).
#
# Все, что видит и делает политика, совпадает с тем, что будет в симуляторе организаторов:
#   - модель: go1_train.xml (тела, массы и суставы как в mujoco_menagerie/unitree_go1);
#   - моторы: tau = kp*(q_des - q) - kd*dq, ограничение 23.7 / 35.55 Н*м (как в go1_mujoco.py);
#   - наблюдения - только то, что есть в /lowstate (гироскоп, наклон из IMU, углы и скорости суставов)
#     плюс команда скорости и прошлое действие. Скорость корпуса политика НЕ видит;
#   - политика 50 Гц; цель сустава за шаг меняется не больше чем на MAX_DELTA и плавно разносится
#     по подшагам - так в развертывании через Safety Block (T2) каждое сообщение меняет цель < 5°.

import jax
import jax.numpy as jp
import mujoco
from brax import base
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

import config as C


def quat_rotate_inverse(q, v):
    # вектор из мировой системы -> в систему корпуса. q = (w, x, y, z)
    w, x, y, z = q
    qv = jp.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = jp.cross(qv, v) * w * 2.0
    c = qv * jp.dot(qv, v) * 2.0
    return a - b + c


class Go1Walk(PipelineEnv):
    def __init__(self, xml_path, mj_model=None, **kwargs):
        if mj_model is None:
            mj_model = mujoco.MjModel.from_xml_path(xml_path)
        sys = mjcf.load_model(mj_model)
        super().__init__(sys=sys, backend='mjx', n_frames=1)
        self._substeps = int(round(C.CTRL_DT / mj_model.opt.timestep))
        self._init_q = jp.array(mj_model.keyframe('home').qpos)
        self._default = jp.array(C.DEFAULT_Q)
        self._q_min = jp.array(C.Q_MIN)
        self._q_max = jp.array(C.Q_MAX)
        self._tau_max = jp.array(C.TORQUE_LIMIT)
        self._feet_site = jp.array([mj_model.site(n).id for n in ['FR', 'FL', 'RR', 'RL']])
        self._feet_geom = jp.array([mj_model.geom(n).id for n in ['FR', 'FL', 'RR', 'RL']])
        self._floor = mj_model.geom('floor').id
        self._trunk_geom = mj_model.geom('trunk_box').id

    # ---------------------------------------------------------------- reset
    def reset(self, rng):
        rng, k1, k2, k3, k4 = jax.random.split(rng, 5)
        qpos = self._init_q
        # немного случайная начальная поза ног и курс
        qpos = qpos.at[7:].add(jax.random.uniform(k1, (12,), minval=-0.05, maxval=0.05))
        yaw = jax.random.uniform(k2, (), minval=-jp.pi, maxval=jp.pi)
        qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
        qvel = jp.zeros(self.sys.nv)
        pipeline_state = self.pipeline_init(qpos, qvel)

        cmd = self._sample_command(k3)
        # параметры моторов этого эпизода (рандомизация): множители kp и kd
        kp_scale = jax.random.uniform(k4, (), minval=0.9, maxval=1.1)
        info = {
            'rng': rng,
            'cmd': cmd,
            'last_act': jp.zeros(12),
            'last_last_act': jp.zeros(12),
            'target': qpos[7:],               # текущая цель суставов (после ограничения шага)
            'feet_air_time': jp.zeros(4),
            'last_contact': jp.zeros(4, dtype=bool),
            'step': 0,
            'kp_scale': kp_scale,
            'push_step': 0,
        }
        obs = self._obs(pipeline_state, info, k1)
        reward, done = jp.zeros(2)
        metrics = {f'r_{k}': jp.zeros(()) for k in C.REWARD_SCALES}
        return State(pipeline_state, obs, reward, done, metrics, info)

    def _sample_command(self, rng):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        vx = jax.random.uniform(k1, (), minval=C.CMD_VX[0], maxval=C.CMD_VX[1])
        vy = jax.random.uniform(k2, (), minval=C.CMD_VY[0], maxval=C.CMD_VY[1])
        wz = jax.random.uniform(k3, (), minval=C.CMD_WZ[0], maxval=C.CMD_WZ[1])
        # иногда - стоять на месте
        still = jax.random.uniform(k4) < C.CMD_STILL_PROB
        return jp.where(still, jp.zeros(3), jp.array([vx, vy, wz]))

    # ---------------------------------------------------------------- step
    def step(self, state, action):
        info = dict(state.info)
        rng, k_noise, k_cmd, k_push = jax.random.split(info['rng'], 4)
        action = jp.clip(action, -1.0, 1.0)

        # действие -> новая цель суставов; шаг цели ограничен (как в развертывании)
        want = self._default + action * C.ACTION_SCALE
        want = jp.clip(want, self._q_min, self._q_max)
        old = info['target']
        new = old + jp.clip(want - old, -C.MAX_DELTA, C.MAX_DELTA)
        kp = C.KP * info['kp_scale']
        kd = C.KD

        # толчок корпуса (рандомизация): иногда даем скорость корпусу
        ps = state.pipeline_state
        push = jax.random.uniform(k_push, (2,), minval=-C.PUSH_VEL, maxval=C.PUSH_VEL)
        do_push = (info['step'] % C.PUSH_EVERY == 0) & (info['step'] > 0)
        qvel = ps.qvel.at[0:2].add(jp.where(do_push, push, 0.0))
        ps = ps.replace(qvel=qvel)

        def substep(i, ps):
            # цель плавно идет от старой к новой (в развертывании - сообщения каждые 5 мс)
            frac = (i + 1.0) / self._substeps
            q_des = old + (new - old) * frac
            q = ps.q[7:]
            dq = ps.qd[6:]
            tau = jp.clip(kp * (q_des - q) - kd * dq, -self._tau_max, self._tau_max)
            return self.pipeline_step(ps, tau)

        ps = jax.lax.fori_loop(0, self._substeps, substep, ps)

        # контакты стоп
        foot_z = ps.site_xpos[self._feet_site][:, 2]
        contact = foot_z < 0.035
        contact_filt = contact | info['last_contact']
        first_contact = (info['feet_air_time'] > 0.0) & contact_filt
        info['feet_air_time'] = info['feet_air_time'] + C.CTRL_DT

        # падение: корпус ниже 0.16 м или наклон больше 50° (как у Judge) - эпизод заканчивается
        up = quat_rotate_inverse(ps.q[3:7], jp.array([0.0, 0.0, 1.0]))
        fallen = (ps.q[2] < C.FALL_HEIGHT) | (up[2] < jp.cos(jp.deg2rad(C.FALL_TILT_DEG)))

        rewards = self._rewards(ps, info, action, new, first_contact, contact, fallen)
        reward = sum(rewards[k] * C.REWARD_SCALES[k] for k in rewards) * C.CTRL_DT
        reward = jp.clip(reward, 0.0, 10000.0) if C.CLIP_REWARD_ZERO else reward

        info['feet_air_time'] = info['feet_air_time'] * ~contact_filt
        info['last_contact'] = contact
        info['last_last_act'] = info['last_act']
        info['last_act'] = action
        info['target'] = new
        info['step'] = info['step'] + 1
        # новая команда раз в CMD_EVERY шагов
        resample = info['step'] % C.CMD_EVERY == 0
        info['cmd'] = jp.where(resample, self._sample_command(k_cmd), info['cmd'])
        info['rng'] = rng

        obs = self._obs(ps, info, k_noise)
        done = fallen.astype(jp.float32)
        metrics = dict(state.metrics)
        metrics.update({f'r_{k}': rewards[k] for k in rewards})
        return state.replace(pipeline_state=ps, obs=obs, reward=reward, done=done, metrics=metrics, info=info)

    # ---------------------------------------------------------------- наблюдения
    def _obs(self, ps, info, rng):
        """Только то, что есть в /lowstate, + команда и прошлое действие (см. config.OBS_*)."""
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        # как в симуляторе организаторов: gyro = qvel[3:6] (угловая скорость в системе корпуса)
        rot = ps.q[3:7]
        gyro = ps.qd[3:6]
        gravity = quat_rotate_inverse(rot, jp.array([0.0, 0.0, -1.0]))
        q = ps.q[7:] - self._default
        dq = ps.qd[6:]
        n = C.NOISE
        gyro = gyro + jax.random.uniform(k1, (3,), minval=-1, maxval=1) * n['gyro']
        gravity = gravity + jax.random.uniform(k2, (3,), minval=-1, maxval=1) * n['gravity']
        q = q + jax.random.uniform(k3, (12,), minval=-1, maxval=1) * n['q']
        dq = dq + jax.random.uniform(k4, (12,), minval=-1, maxval=1) * n['dq']
        return jp.concatenate([
            gyro * C.OBS_SCALE['gyro'],
            gravity,
            q,
            dq * C.OBS_SCALE['dq'],
            info['last_act'],
            info['cmd'] * jp.array(C.OBS_SCALE['cmd']),
        ])

    # ---------------------------------------------------------------- награды
    def _rewards(self, ps, info, action, target, first_contact, contact, fallen):
        rot = ps.q[3:7]
        vel = quat_rotate_inverse(rot, ps.qd[0:3])         # скорость корпуса в его системе (только для награды)
        ang = ps.qd[3:6]
        gravity = quat_rotate_inverse(rot, jp.array([0.0, 0.0, -1.0]))
        cmd = info['cmd']
        q = ps.q[7:]
        dq = ps.qd[6:]
        tau = jp.clip(C.KP * info['kp_scale'] * (target - q) - C.KD * dq, -self._tau_max, self._tau_max)
        moving = jp.linalg.norm(cmd) > 0.05
        return {
            'track_lin': jp.exp(-jp.sum(jp.square(cmd[:2] - vel[:2])) / C.TRACK_SIGMA),
            'track_ang': jp.exp(-jp.square(cmd[2] - ang[2]) / C.TRACK_SIGMA),
            'lin_z': jp.square(vel[2]),
            'ang_xy': jp.sum(jp.square(ang[:2])),
            'orientation': jp.sum(jp.square(gravity[:2])),
            'height': jp.square(ps.q[2] - C.BASE_HEIGHT),
            'torques': jp.sum(jp.square(tau)),
            'action_rate': jp.sum(jp.square(action - info['last_act'])),
            'action_acc': jp.sum(jp.square(action - 2 * info['last_act'] + info['last_last_act'])),
            'dof_vel': jp.sum(jp.square(dq)),
            'pose': jp.sum(jp.square(q - self._default)) * (~moving),
            'feet_air': jp.sum((info['feet_air_time'] - C.AIR_TIME) * first_contact) * moving,
            'stand_still': jp.sum(jp.abs(q - self._default)) * (~moving),
            'termination': fallen.astype(jp.float32),
        }
