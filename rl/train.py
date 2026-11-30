#!/usr/bin/env python3
# Обучение политики ходьбы Go1 (PPO, Brax + MJX на GPU)
#
# Запуск:   python train.py [папка_результата] [--quick]
# Результат: params.pkl (все веса Brax), policy.npz (веса политики для узла развертывания),
#            log.csv (журнал обучения), config.json (конфигурация), train_output.txt.

import csv
import functools
import json
import os
import sys
import time

import jax
import numpy as np
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

import config as C
from go1_env import Go1Walk

HERE = os.path.dirname(os.path.abspath(__file__))


def domain_randomize(env):
    """Случайные параметры модели для каждой среды: трение стоп и пола, масса корпуса."""
    feet = env._feet_geom
    floor = env._floor

    def fn(sys, rng):
        @jax.vmap
        def rand(rng):
            k1, k2 = jax.random.split(rng)
            fr = jax.random.uniform(k1, minval=C.FRICTION[0], maxval=C.FRICTION[1])
            friction = sys.geom_friction.at[feet, 0].set(fr).at[floor, 0].set(fr)
            mass = sys.body_mass.at[1].add(jax.random.uniform(k2, minval=C.TRUNK_MASS_ADD[0],
                                                              maxval=C.TRUNK_MASS_ADD[1]))
            return friction, mass

        friction, mass = rand(rng)
        in_axes = jax.tree_util.tree_map(lambda x: None, sys)
        in_axes = in_axes.tree_replace({'geom_friction': 0, 'body_mass': 0})
        sys = sys.tree_replace({'geom_friction': friction, 'body_mass': mass})
        return sys, in_axes
    return fn


def export_policy(params, path):
    """Веса политики -> npz для numpy-узла: нормализация наблюдений + слои MLP."""
    normalizer, policy = params[0], params[1]
    out = {'obs_mean': np.asarray(normalizer.mean), 'obs_std': np.asarray(normalizer.std)}
    layers = policy['params']
    names = sorted(layers.keys(), key=lambda n: int(n.split('_')[-1]))
    for i, n in enumerate(names):
        out[f'w{i}'] = np.asarray(layers[n]['kernel'])
        out[f'b{i}'] = np.asarray(layers[n]['bias'])
    out['n_layers'] = np.array(len(names))
    np.savez(path, **out)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else os.path.join(HERE, 'run')
    quick = '--quick' in sys.argv
    os.makedirs(out_dir, exist_ok=True)

    cfg = dict(C.PPO)
    if quick:
        cfg.update(num_timesteps=2_000_000, num_evals=2, num_envs=1024)
    env = Go1Walk(os.path.join(HERE, 'go1_train.xml'))
    eval_env = Go1Walk(os.path.join(HERE, 'go1_train.xml'))

    config_dump = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    config_dump['PPO'] = cfg
    config_dump['jax_devices'] = [str(d) for d in jax.devices()]
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config_dump, f, indent=2, default=str)

    log_path = os.path.join(out_dir, 'log.csv')
    t0 = time.time()
    rows = []

    def progress(step, metrics):
        row = {'step': int(step), 'wall_s': round(time.time() - t0, 1)}
        for k, v in metrics.items():
            if k.startswith('eval/') or k.startswith('training/'):
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    pass
        rows.append(row)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('step', 'wall_s'), k))
        with open(log_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"step {step:>11,}  t {row['wall_s']:>7.0f}s  reward {row.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len {row.get('eval/avg_episode_length', float('nan')):6.0f}  "
              f"track {row.get('eval/episode_r_track_lin', float('nan')):7.3f}", flush=True)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=C.POLICY_LAYERS,
        value_hidden_layer_sizes=C.VALUE_LAYERS)

    make_inference, params, _ = ppo.train(
        environment=env, eval_env=eval_env, network_factory=network_factory,
        randomization_fn=domain_randomize(env), progress_fn=progress, **cfg)

    brax_model.save_params(os.path.join(out_dir, 'params.pkl'), params)
    export_policy(params, os.path.join(out_dir, 'policy.npz'))
    print(f'done in {time.time() - t0:.0f} s, saved to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
