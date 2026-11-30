#!/usr/bin/env python3
# ROS 2 узел ходьбы T3: /cmd_vel + /lowstate -> политика -> /lowcmd_bare
#
# Дальше команды идут через Safety Block (safety/safety_node.py): /lowcmd_bare -> /lowcmd.
# Время берем из /lowstate (поле tick - время симуляции в мс), сообщение приходит 500 раз в секунду.
#   - раз в 20 мс (50 Гц) политика считает новую цель суставов;
#   - каждые 5 мс в /lowcmd_bare уходит очередная четверть шага к новой цели
#     (так при обучении, и каждое сообщение меняет цель меньше 5° - лимит Safety Block).
# Курс держим по IMU: робот идет прямо, пока Judge не просит поворот.

import math
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist
from unitree_go.msg import LowCmd, LowState

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy, KP, KD, next_target

POLICY_DT = 0.02      # политика 50 Гц
MSG_DT = 0.005        # сообщения в /lowcmd_bare 200 Гц
SUBSTEPS = 4          # 0.02 / 0.005
HEADING_GAIN = 1.0    # поправка курса: wz = 1.0 * (курс_цель - курс)
HEADING_MAX = 0.3     # рад/с


def yaw_of(w, x, y, z):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class WalkNode(Node):
    def __init__(self):
        super().__init__('walk_node')
        self.policy = Policy()
        self.cmd = np.zeros(3)          # vx, vy, wz от Judge
        self.now = 0.0                  # время симуляции из /lowstate, с
        self.target = None              # текущая цель суставов
        self.step_from = None           # шаг цели: откуда и куда (интерполяция по 5 мс)
        self.step_to = None
        self.sub = SUBSTEPS
        self.last_action = np.zeros(12)
        self.yaw_ref = None             # курс, который держим
        self.next_policy = None
        self.next_msg = None
        self.steps = 0
        self.last_print = 0.0

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(LowState, '/lowstate', self.on_state, qos)
        # /cmd_vel: последняя команда действует, пока не придет новая. Принимаем и обычную публикацию,
        # и сохраненное (transient_local) сообщение - на случай, если Judge опубликует скорость один раз.
        for durability in (DurabilityPolicy.VOLATILE, DurabilityPolicy.TRANSIENT_LOCAL):
            self.create_subscription(Twist, '/cmd_vel', self.on_cmd, QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5, durability=durability))
        self.pub = self.create_publisher(LowCmd, '/lowcmd_bare', 10)
        self.get_logger().info('walk node started: policy 50 hz, /lowcmd_bare 200 hz, kp %.0f kd %.1f' % (KP, KD))

    def on_cmd(self, msg):
        v = [msg.linear.x, msg.linear.y, msg.angular.z]
        if all(math.isfinite(a) for a in v):
            self.cmd = np.array(v)

    def on_state(self, msg):
        self.now = msg.tick / 1000.0                    # время симуляции, с
        q = np.array([msg.motor_state[i].q for i in range(12)])
        dq = np.array([msg.motor_state[i].dq for i in range(12)])
        quat = np.array(msg.imu_state.quaternion)       # w, x, y, z
        gyro = np.array(msg.imu_state.gyroscope)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq)) and np.all(np.isfinite(quat))
                and np.all(np.isfinite(gyro))):
            return
        yaw = yaw_of(*quat)

        if self.target is None:
            # первое состояние: начинаем с текущей позы
            self.target = q.copy()
            self.step_from = self.step_to = q.copy()
            self.yaw_ref = yaw
            self.next_policy = self.now
            self.next_msg = self.now

        if self.now >= self.next_policy:
            self.run_policy(q, dq, quat, gyro, yaw)
            self.next_policy += POLICY_DT
            if self.next_policy < self.now:            # отстали (например, пауза) - не догоняем пачкой
                self.next_policy = self.now + POLICY_DT

        if self.now >= self.next_msg:
            if self.sub < SUBSTEPS:
                self.sub += 1
            q_des = self.step_from + (self.step_to - self.step_from) * self.sub / SUBSTEPS
            self.publish(q_des)
            self.next_msg += MSG_DT
            if self.next_msg < self.now:
                self.next_msg = self.now + MSG_DT

    def run_policy(self, q, dq, quat, gyro, yaw):
        cmd = self.cmd.copy()
        # курс: если поворот не просят - держим запомненный, иначе запоминаем текущий
        if abs(cmd[2]) > 1e-3:
            self.yaw_ref = yaw
        else:
            err = (self.yaw_ref - yaw + math.pi) % (2 * math.pi) - math.pi
            cmd[2] = float(np.clip(HEADING_GAIN * err, -HEADING_MAX, HEADING_MAX))
        action = self.policy.act(self.policy.obs(gyro, quat, q, dq, self.last_action, cmd))
        if not np.all(np.isfinite(action)):
            action = np.zeros(12)
        self.last_action = action
        self.step_from = self.step_to.copy()
        self.step_to = next_target(self.step_to, action)
        self.sub = 0
        self.steps += 1
        if self.now - self.last_print > 5.0:
            self.last_print = self.now
            self.get_logger().info(f'policy steps {self.steps}, cmd vx {cmd[0]:.2f} vy {cmd[1]:.2f} wz {cmd[2]:.2f}')

    def publish(self, q_des):
        msg = LowCmd()
        msg.head = [0xFE, 0xEF]
        msg.level_flag = 0xFF
        for i in range(12):
            m = msg.motor_cmd[i]
            m.mode = 10
            m.q = float(q_des[i])
            m.dq = 0.0
            m.kp = KP
            m.kd = KD
            m.tau = 0.0
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = WalkNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
