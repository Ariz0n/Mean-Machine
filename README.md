# Go1 — задание T3 (ходьба с RL-политикой)

Политику ходьбы мы обучили сами (PPO, MuJoCo MJX на GPU), готовые политики не используются.
Команды политики проходят через Safety Block по требованиям T2.

## Обучение

Все для подтверждения самостоятельного обучения лежит в `rl/`:

- `rl/go1_env.py` — среда обучения: модель Go1, закон моторов, наблюдения и награды;
- `rl/go1_train.xml` — модель Go1 для обучения;
- `rl/config.py` — конфигурация обучения (наблюдения, награды, рандомизация, PPO);
- `rl/train.py` — запуск обучения (`python train.py <папка_результата>`);
- `rl/requirements.txt` — версии библиотек, на которых шло обучение;
- `rl/runs/v1/` — результат обучения: `params.pkl` (все веса), `policy.npz` (веса политики),
  `config.json` (конфигурация запуска), `log.csv` и `train_output.txt` (журнал обучения).

Обучение: PPO (Brax), 4096 сред параллельно, 150 млн шагов, около 35 минут на RTX 4060.

## Файлы

- `walk/walk_node.py` — ROS 2 узел политики
- `walk/policy.py` — вычисление политики (numpy)
- `walk/policy.npz` — веса политики
- `walk/t3.launch.py` — запуск T3
- `safety/safety.py` — логика проверок Safety Block
- `safety/collision.py` — проверка самоколлизий в MuJoCo
- `safety/safety_node.py` — ROS 2 узел Safety Block
- `entrypoint.sh` — запуск контейнера
- `Dockerfile` — сборка образа

## Сборка образа

```bash
docker build --platform linux/amd64 -t go1-t3:dev .
```
