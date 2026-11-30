# Запуск T3: политика ходьбы + Safety Block (из T2)
#   walk_node:   /cmd_vel + /lowstate -> /lowcmd_bare
#   safety_node: /lowcmd_bare -> проверки T2 -> /lowcmd

import os

from launch import LaunchDescription
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
SAFETY_DIR = os.path.join(os.path.dirname(HERE), 'safety')


def generate_launch_description():
    return LaunchDescription([
        Node(executable=os.path.join(SAFETY_DIR, 'safety_node.py'), name='safety_node', output='screen',
             respawn=True, respawn_delay=1.0),
        Node(executable=os.path.join(HERE, 'walk_node.py'), name='walk_node', output='screen',
             respawn=True, respawn_delay=1.0),
    ])
