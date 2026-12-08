"""Pair the archived baselines and frozen RL policies on official Long cases."""
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
OUT = PROJECT / 'outputs/reinflow-full'
ARCHIVE = ROOT / 'results/vlanext-long'
ARMS = ('released', 'meanflow', 'ppo', 'grpo')


def read(path):
    return json.loads(path.read_text())


def standard_archive(directory, tasks):
    path, = directory.glob('libero_*_libero_SR*/eval.log')
    pattern = re.compile(r'Episode result: task=(\d+)/10 trial=(\d+) success=(True|False) rollout_steps=(\d+)')
    rows = []
    for task_id, trial, success, steps in pattern.findall(path.read_text()):
        index = int(task_id) - 1
        rows.append(dict(index=index, name=tasks[index], state=int(trial), category=None,
                         steps=int(steps), success=success == 'True'))
    return rows


def validate(rows, roster):
    if len(rows) != len(roster):
        raise ValueError(f'Incomplete evaluation: {len(rows)}/{len(roster)}')
    for row, identity in zip(rows, roster):
        if (row['name'], row['state'], row['index'], row['category']) != identity:
            raise ValueError(f'Mismatched episode: {identity}')
        if type(row['success']) is not bool or not 0 <= row['steps'] <= 520 or (not row['success'] and row['steps'] != 520):
            raise ValueError(f'Invalid episode outcome: {identity}')


def baselines(suite):
    base = sorted(p.stem for p in (ROOT / 'libero-simulator/libero/libero/bddl_files/libero_10').glob('*.bddl'))
    if suite == 'standard':
        ref = read(PROJECT / 'reference/libero-long.json')
        tasks = []
        for entry in ref['per_task']:
            task, = [name for name in base if name.endswith('_' + entry['task'].replace(' ', '_'))]
            tasks.append(task)
        roster = [(name, start, i, None) for i, name in enumerate(tasks) for start in range(50)]
        arms = {a: standard_archive(ARCHIVE / d, tasks) for a, d in (
            ('released', 'released-eval'), ('meanflow', 'robust-loss/libero-long-meanflow-1gpu'))}
    else:
        directory = ARCHIVE / 'libero-plus-long/full'
        arms = {a: read(directory / d / 'episodes.json') for a, d in (
            ('released', 'flow_matching'), ('meanflow', 'meanflow'))}
        manifest = read(ROOT / 'libero-plus/libero/libero/benchmark/task_classification.json')['libero_10']
        categories = {r['name']: r['category'] for r in manifest}
        names = [r['name'] for r in arms['meanflow']]
        if set(names) != set(categories) or len(names) != len(set(names)) or len(names) != 2519:
            raise ValueError('Incomplete official Plus roster')
        roster = [(name, 0, i, categories[name]) for i, name in enumerate(names)]
    for arm, expected in zip(('released', 'meanflow'), (470, 471) if suite == 'standard' else (2026, 1981)):
        validate(arms[arm], roster)
        if sum(r['success'] for r in arms[arm]) != expected:
            raise ValueError(f'{arm} does not reproduce the published count')
    return roster, base, arms


def summarize(arms, mask, tasks, bootstrap=False):
    if bootstrap:
        task_names, cluster = np.unique(tasks[mask], return_inverse=True)
        draws = np.random.default_rng(42).integers(len(task_names), size=(20000, len(task_names)))
        sampled_sizes = np.bincount(cluster)[draws].sum(axis=1)
    n = int(mask.sum())
    result = dict(trials=n, scores={}, paired={})
    for key, values in arms.items():
        successes = int(values[mask].sum())
        result['scores'][key] = dict(successes=successes, percent=round(100 * successes / n, 3))
    for older, newer in combinations(arms, 2):
        diff = arms[newer][mask].astype(int) - arms[older][mask].astype(int)
        pair = dict(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                    difference_pp=round(100 * diff.mean(), 3))
        if bootstrap:
            diffs = np.bincount(cluster, weights=diff)
            deltas = 100 * diffs[draws].sum(axis=1) / sampled_sizes
            pair['task_bootstrap_95_pp'] = np.percentile(deltas, [2.5, 97.5]).round(3).tolist()
        result['paired'][f'{newer}_vs_{older}'] = pair
    return result


def report(suite):
    roster, base, arms = baselines(suite)
    for arm in ARMS[2:]:
        arms[arm] = read(OUT / suite / arm / 'episodes.json')
        validate(arms[arm], roster)
    scores = {key: np.array([r['success'] for r in values]) for key, values in arms.items()}
    training = [row for group in read(PROJECT / 'outputs/reinflow-grpo/protocol.json')['rounds'] for row in group]
    used_variants = {r['variant'] for r in training}
    used_nominal = {(r['task'], r['start']) for r in training if r['family'] == 'nominal'}
    used_variant_starts = {(r['variant'], r['start']) for r in training}
    names = [r[0] for r in roster]
    tasks = []
    for name in names:
        task, = [t for t in base if name == t or name.startswith(t + '_')]
        tasks.append(task)
    tasks = np.asarray(tasks)
    all_cases = np.ones(len(roster), dtype=bool)
    overlap = np.array([(name, start) in used_nominal if suite == 'standard' else name in used_variants
                        for name, start, _, _ in roster])
    result = {'overall': summarize(scores, all_cases, tasks, True)}
    label = 'nominal_training_start' if suite == 'standard' else 'training_variant'
    for tag, mask in [('seen', overlap), ('unseen', ~overlap)]:
        result[f'{tag}_{label}'] = summarize(scores, mask, tasks, True)
    result['by_task'] = {t: summarize(scores, tasks == t, tasks) for t in base}
    if suite == 'plus':
        result['exact_training_variant_state_matches'] = sum((name, start) in used_variant_starts for name, start, _, _ in roster)
        cats = np.array([r[3] for r in roster])
        result['by_category'] = {cat: summarize(scores, cats == cat, tasks) for cat in sorted(set(cats))}
    return result


def write_summary(reports):
    lines = ['# Frozen RL checkpoints on LIBERO Long', '',
             'Both RL checkpoints use the supervised one-step MeanFlow model after 2,000 supervised steps. '
             'Each RL arm completed two 80-episode training rounds. Evaluation uses seed 42, '
             '32 parallel environments, 10 settling steps, eight actions per chunk, and a 520-step horizon. '
             'The released VLANeXt baseline uses five flow steps.', '']
    labels = dict(released='Released VLANeXt', meanflow='Supervised MeanFlow', ppo='PPO', grpo='GRPO')
    for suite, report in reports.items():
        title = 'LIBERO-Long' if suite == 'standard' else 'LIBERO-Plus Long'
        overall = report['overall']
        lines += [f'## {title}', '', '| Policy | Successes | Trials | Success rate |', '|---|---:|---:|---:|']
        for arm, score in overall['scores'].items():
            lines.append(f"| {labels[arm]} | {score['successes']} | {overall['trials']} | {score['percent']:.2f}% |")
        lines += ['', '| Policy difference | Gained | Lost | Change (pp) | Task-bootstrap 95% interval (pp) |',
                  '|---|---:|---:|---:|---:|']
        for key, values in overall['paired'].items():
            newer, older = key.split('_vs_')
            lo, hi = values['task_bootstrap_95_pp']
            lines.append(f"| {labels[newer]} minus {labels[older]} | {values['gained']} | {values['lost']} | "
                         f"{values['difference_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines += ['', '| RL training overlap | Trials | Released VLANeXt | Supervised MeanFlow | PPO | GRPO |',
                  '|---|---:|---:|---:|---:|---:|']
        for tag in ('seen', 'unseen'):
            label = 'nominal_training_start' if suite == 'standard' else 'training_variant'
            name = 'nominal task and start' if suite == 'standard' else 'perturbation variant'
            group = report[f'{tag}_{label}']
            values = ' | '.join(f"{group['scores'][arm]['percent']:.2f}%" for arm in ARMS)
            lines.append(f"| {name.capitalize()} {tag} during RL | {group['trials']} | {values} |")
        if suite == 'plus':
            lines += ['', f"The full suite uses state index 0. The number of exact variant and start "
                          f"pairs shared with RL training was {report['exact_training_variant_state_matches']}."]
        lines += ['']
    lines += ['Each comparison pairs the same official task or variant and initial state. '
              'Policy noise uses the archived global generator and live batch ordering. '
              'Intervals resample the ten base tasks jointly across policies with 20,000 replicates. '
              'They describe task variation for these frozen checkpoints and one training seed.']
    tmp = OUT / 'summary.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(OUT / 'summary.md')


if __name__ == '__main__':
    reports = {}
    for suite in ('standard', 'plus'):
        result = report(suite)
        path = OUT / suite / 'comparison.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2) + '\n')
        tmp.replace(path)
        reports[suite] = result
        print(suite, result['overall'])
    write_summary(reports)
