import json
from collections import defaultdict

import matplotlib.pyplot as plt

SUMMARY_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_summary.json'
OUT_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_delta_bars.png'
STEPS_ORDER = ['100', '300', '500']


def load_means(summary_path):
    with open(summary_path) as f:
        data = json.load(f)

    by_env = defaultdict(dict)
    for exp, vals in data['experiments'].items():
        parts = exp.split('_')
        if len(parts) < 4:
            continue
        model = parts[0]
        steps = parts[-1]
        method = parts[-2]
        env = '_'.join(parts[1:-2])
        if model != 'qwen':
            continue
        if vals.get('status') != 'ok':
            continue
        by_env.setdefault(env, {}).setdefault(steps, {})[method] = vals['mean']

    return by_env


def plot_delta_bars(by_env, steps_order, out_path):
    deltas_by_step = {s: [] for s in steps_order}
    labels_by_step = {s: [] for s in steps_order}

    for env in sorted(by_env.keys()):
        for step in steps_order:
            methods = by_env[env].get(step, {})
            baseline = methods.get('baseline')
            cbrl = methods.get('cbrl')
            if baseline is None or cbrl is None:
                continue
            deltas_by_step[step].append(cbrl - baseline)
            labels_by_step[step].append(env)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)

    for ax, step in zip(axes, steps_order):
        deltas = deltas_by_step[step]
        labels = labels_by_step[step]
        x = list(range(len(labels)))
        colors = ['#2ca02c' if d >= 0 else '#d62728' for d in deltas]
        ax.bar(x, deltas, color=colors)
        ax.axhline(0, color='black', linewidth=1, alpha=0.6)
        ax.set_title(f'{step} steps')
        ax.set_xticks(x, labels, rotation=45, ha='right')
        ax.grid(True, axis='y', linestyle=':', alpha=0.4)

    axes[0].set_ylabel('Delta (CBRL - Baseline)')
    fig.suptitle('CBRL vs Baseline Delta by Environment', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')


def main():
    by_env = load_means(SUMMARY_PATH)
    plot_delta_bars(by_env, STEPS_ORDER, OUT_PATH)


if __name__ == '__main__':
    main()
