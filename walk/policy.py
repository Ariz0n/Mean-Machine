# Политика ходьбы (обученная нами, см. rl/) - вычисление на numpy, без PyTorch и JAX.
#
# Сеть: нормализация наблюдений -> MLP (swish) -> tanh. Веса - policy.npz (экспорт из rl/train.py).
# Наблюдения и действия - ровно как при обучении (rl/config.py, rl/go1_env.py).

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# те же числа, что в rl/config.py
DEFAULT_Q = np.array([0.0, 0.9, -1.8] * 4)          # поза стоя, порядок FR, FL, RR, RL
Q_MIN = np.array([-0.863, -0.686, -2.818] * 4)
Q_MAX = np.array([0.863, 4.501, -0.888] * 4)
KP = 35.0
KD = 0.5
ACTION_SCALE = 0.25
MAX_DELTA = 0.3                                     # цель сустава за шаг 20 мс меняется не больше, рад
OBS_SCALE_GYRO = 0.25
OBS_SCALE_DQ = 0.05
OBS_SCALE_CMD = np.array([2.0, 2.0, 0.25])


def gravity_in_body(quat_wxyz):
    # вектор (0, 0, -1) из мировой системы -> в систему корпуса
    w, x, y, z = quat_wxyz
    qv = np.array([x, y, z])
    v = np.array([0.0, 0.0, -1.0])
    return v * (2 * w * w - 1) - np.cross(qv, v) * w * 2 + qv * np.dot(qv, v) * 2


class Policy:
    def __init__(self, path=os.path.join(HERE, 'policy.npz')):
        p = np.load(path)
        self.mean = p['obs_mean']
        self.std = p['obs_std']
        n = int(p['n_layers'])
        self.layers = [(p[f'w{i}'], p[f'b{i}']) for i in range(n)]

    def obs(self, gyro, quat_wxyz, q, dq, last_action, cmd):
        return np.concatenate([
            np.asarray(gyro) * OBS_SCALE_GYRO,
            gravity_in_body(quat_wxyz),
            np.asarray(q) - DEFAULT_Q,
            np.asarray(dq) * OBS_SCALE_DQ,
            last_action,
            np.asarray(cmd) * OBS_SCALE_CMD,
        ])

    def act(self, obs):
        x = (obs - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = x / (1.0 + np.exp(-x))          # swish
        return np.tanh(x[:12])                      # первая половина выхода - среднее действие


def next_target(old_target, action):
    """Действие -> новая цель суставов: поза стоя + 0.25 * действие, в пределах суставов,
    шаг не больше MAX_DELTA (как при обучении)."""
    want = np.clip(DEFAULT_Q + np.clip(action, -1, 1) * ACTION_SCALE, Q_MIN, Q_MAX)
    return old_target + np.clip(want - old_target, -MAX_DELTA, MAX_DELTA)
