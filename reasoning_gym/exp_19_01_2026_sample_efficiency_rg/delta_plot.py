import json
from collections import defaultdict

import matplotlib.pyplot as plt

SUMMARY_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_summary.json'
OUT_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_delta_plot.png'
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


def compute_deltas(by_env, steps_order):
    plot_envs = []
    plot_deltas = []
    for env in sorted(by_env.keys()):
        deltas = []
        has_any = False
        for step in steps_order:
            methods = by_env[env].get(step, {})
            baseline = methods.get('baseline')
            cbrl = methods.get('cbrl')
            if baseline is None or cbrl is None:
                deltas.append(None)
            else:
                deltas.append(cbrl - baseline)
                has_any = True
        if has_any:
            plot_envs.append(env)
            plot_deltas.append(deltas)

    return plot_envs, plot_deltas


def plot_deltas(plot_envs, plot_deltas, steps_order, out_path):
    fig, ax = plt.subplots(figsize=(7, 4))

    x = list(range(len(steps_order)))
    for env, deltas in zip(plot_envs, plot_deltas):
        y = [d if d is not None else float('nan') for d in deltas]
        ax.plot(x, y, marker='o', linewidth=1.5, label=env)

    ax.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.6)
    ax.set_xticks(x, steps_order)
    ax.set_xlabel('Steps')
    ax.set_ylabel('Delta (CBRL - Baseline)')
    ax.set_title('Sample Efficiency Delta by Environment')
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(True, axis='y', linestyle=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)


def main():
    by_env = load_means(SUMMARY_PATH)
    envs, deltas = compute_deltas(by_env, STEPS_ORDER)
    plot_deltas(envs, deltas, STEPS_ORDER, OUT_PATH)


if __name__ == '__main__':
    main()
