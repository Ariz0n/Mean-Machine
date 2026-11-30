# Конфигурация обучения политики ходьбы Go1 (T3)
# Эти же числа (порядок наблюдений, масштабы, kp/kd, шаг цели) использует узел политики при развертывании.

# --- робот и управление (как в симуляторе организаторов) ---
CTRL_DT = 0.02                                  # политика 50 Гц
DEFAULT_Q = [0.0, 0.9, -1.8] * 4                # поза стоя (keyframe "home"), порядок FR, FL, RR, RL
Q_MIN = [-0.863, -0.686, -2.818] * 4            # пределы суставов (как в T2)
Q_MAX = [0.863, 4.501, -0.888] * 4
TORQUE_LIMIT = [23.7, 23.7, 35.55] * 4          # пределы моментов Go1
KP = 35.0                                       # коэффициенты в LowCmd
KD = 0.5
ACTION_SCALE = 0.25                             # цель = поза стоя + 0.25 * действие
MAX_DELTA = 0.3                                 # цель сустава за шаг 20 мс меняется не больше, рад
                                                # (в развертывании 4 сообщения по 5 мс: < 4.3° каждое, лимит T2 - 5°)

# --- наблюдения: [гироскоп(3), гравитация в системе корпуса(3), q - поза стоя(12),
#                  dq(12), прошлое действие(12), команда vx, vy, wz(3)] = 45 чисел ---
OBS_SIZE = 45
OBS_SCALE = {'gyro': 0.25, 'dq': 0.05, 'cmd': [2.0, 2.0, 0.25]}
NOISE = {'gyro': 0.2, 'gravity': 0.05, 'q': 0.01, 'dq': 1.5}

# --- команды скорости при обучении ---
CMD_VX = (-0.2, 0.8)
CMD_VY = (-0.3, 0.3)
CMD_WZ = (-0.8, 0.8)
CMD_STILL_PROB = 0.1
CMD_EVERY = 250                                  # новая команда раз в 5 с

# --- рандомизация ---
PUSH_EVERY = 250                                 # толчок раз в 5 с
PUSH_VEL = 0.5                                   # м/с
FRICTION = (0.4, 1.2)                            # трение стоп о пол
TRUNK_MASS_ADD = (-0.5, 1.5)                     # добавка к массе корпуса, кг

# --- падение (как у Judge) ---
FALL_HEIGHT = 0.16
FALL_TILT_DEG = 50.0

# --- награды ---
TRACK_SIGMA = 0.25
BASE_HEIGHT = 0.27
AIR_TIME = 0.1
CLIP_REWARD_ZERO = False
REWARD_SCALES = {
    'track_lin': 1.5,
    'track_ang': 0.8,
    'lin_z': -2.0,
    'ang_xy': -0.05,
    'orientation': -5.0,
    'height': -10.0,
    'torques': -2e-4,
    'action_rate': -0.01,
    'action_acc': -0.005,
    'dof_vel': -1e-4,
    'pose': -0.5,
    'feet_air': 1.0,
    'stand_still': -0.5,
    'termination': -100.0,
}

# --- PPO ---
PPO = dict(
    num_timesteps=150_000_000,
    num_evals=15,
    episode_length=1000,
    num_envs=4096,
    batch_size=512,
    num_minibatches=32,
    unroll_length=20,
    num_updates_per_batch=4,
    learning_rate=3e-4,
    entropy_cost=1e-2,
    discounting=0.97,
    reward_scaling=1.0,
    normalize_observations=True,
    action_repeat=1,
    max_grad_norm=1.0,
    clipping_epsilon=0.2,
    seed=0,
)
POLICY_LAYERS = (512, 256, 128)
VALUE_LAYERS = (512, 256, 128)
