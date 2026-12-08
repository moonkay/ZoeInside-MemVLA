"""Reconstruct the recorded hard/stage/validation-aware training index set."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(dataset_root, metadata_dir, rates_file, output_dir, seed=429):
    episodes = json.loads((dataset_root/'meta/_conversion_state.json').read_text())['done_episodes']
    rates = json.loads(rates_file.read_text())
    labels = {}
    for file in metadata_dir.glob('record_dataset_*_metadata.json'):
        for record in json.loads(file.read_text())['records']:
            labels[f"{record['task']}/episode_{record['episode']}"] = record['difficulty']
    columns = ['index', 'episode_index', 'frame_index', 'is_video_demo', 'subtask_online_index', 'task_index']
    frame = pd.read_parquet(dataset_root/'data', columns=columns)

    def flat(name):
        return np.asarray(frame[name].tolist()).reshape(-1)

    if not np.array_equal(flat('index'), np.arange(len(frame))):
        raise ValueError('LeRobot rows are not in the recorded conversion order')
    anchors = np.flatnonzero(~flat('is_video_demo').astype(bool))
    if len(episodes) != 1600 or len(set(episodes)) != 1600 or len(anchors) != 476857:
        raise ValueError('This recipe targets the original 1600-episode conversion')
    episode_indices = flat('episode_index')[anchors]
    tasks = np.array([name.split('/')[0] for name in episodes])[episode_indices]
    hard = np.array([labels[name] == 'hard' for name in episodes])[episode_indices]
    subtasks = pd.read_parquet(dataset_root/'meta/subtasks.parquet').reset_index().set_index('subtask_index').iloc[:, 0]
    stage = subtasks.str.match(r'(?i)^(insert|press|put|place|release)\b').loc[
        flat('subtask_online_index')[anchors]
    ].to_numpy()
    val = pd.Series(tasks).map(rates).to_numpy()
    if not np.isfinite(val).all() or (val < 0).any() or (val > 1).any():
        raise ValueError('A finite validation success rate in [0,1] is required for every task')
    focus = hard | stage | (val < .9)
    weights = focus * (1 + 2*hard.astype(float) + 2*stage.astype(float)) * (1 + 5*(1-val))
    rng = np.random.default_rng(seed)
    budget = round(len(anchors)/3)
    selected = rng.choice(len(anchors), budget//12, replace=False, p=weights/weights.sum())
    copies = np.full(len(selected), 10)
    deficit = 1-val[selected]
    if deficit.sum() <= 0:
        raise ValueError('The historical recipe requires a positive validation deficit')
    copies += rng.multinomial(budget-copies.sum(), deficit/deficit.sum())
    indices = np.concatenate([np.arange(len(anchors)), np.repeat(selected, copies)])
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir/'anchors.npy', anchors)
    np.save(output_dir/'indices.npy', indices)
    pd.DataFrame(dict(
        row=anchors[selected], episode=episode_indices[selected], frame=flat('frame_index')[anchors][selected],
        task=tasks[selected], hard=hard[selected], stage=stage[selected], val=val[selected], extra=copies,
    )).to_csv(output_dir/'selection.csv', index=False)
    print(json.dumps({'anchors': len(anchors), 'indices': len(indices), 'selected': len(selected),
                      'extra_copies': int(copies.sum()), 'min_extra': int(copies.min()), 'max_extra': int(copies.max())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--metadata-dir', type=Path, default=Path('robomme_sim/robomme/env_metadata/train'))
    parser.add_argument('--validation-rates', type=Path, default=Path('data/resampling/validation_rates.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=429)
    args = parser.parse_args()
    prepare(args.dataset_root, args.metadata_dir, args.validation_rates, args.output_dir, args.seed)
