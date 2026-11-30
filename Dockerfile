# Образ для T3
# Берем образ симулятора организаторов: там уже есть Ubuntu 22.04, ROS 2 Humble, Cyclone DDS,
# сообщения unitree_go, MuJoCo 3.3.7 и модель Go1 (для Safety Block), numpy.
FROM registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim@sha256:c79ddbece6cc7d00f114a9a9a09be0bae061ebb35ca722bcbe51bf75fce1b2e3

USER root

COPY safety/ /opt/go1/safety/
COPY walk/ /opt/go1/walk/
COPY entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh /opt/go1/safety/safety_node.py /opt/go1/walk/walk_node.py \
    && chmod -R a+rX /opt/go1 \
    && bash -c ". /opt/ros/humble/setup.bash && . /home/ros/go1_ws/install/setup.bash \
                && python3 -c 'import numpy, mujoco, unitree_go.msg' && test -f /opt/go1/walk/policy.npz"

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    ROS_LOG_DIR=/tmp/ros_logs \
    PYTHONDONTWRITEBYTECODE=1 \
    SCENE_FILE=/opt/mujoco_menagerie/unitree_go1/scene.xml \
    PAIRS_FILE=/opt/go1/safety/pairs.csv

# без root
USER ros
WORKDIR /tmp
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ping"]
