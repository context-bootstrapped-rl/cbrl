import json
from collections import defaultdict

import matplotlib.pyplot as plt

SUMMARY_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_summary.json'
OUT_PATH = '/home/saagashe/CO-Agents/training/sample_efficiency_wins_by_step.png'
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


def plot_wins_by_step(by_env, steps_order, out_path):
    wins = []
    losses = []
    ties = []

    for step in steps_order:
        win = loss = tie = 0
        for env in by_env.keys():
            methods = by_env[env].get(step, {})
            baseline = methods.get('baseline')
            cbrl = methods.get('cbrl')
            if baseline is None or cbrl is None:
                continue
            if cbrl > baseline:
                win += 1
            elif cbrl < baseline:
                loss += 1
            else:
                tie += 1
        wins.append(win)
        losses.append(loss)
        ties.append(tie)

    x = list(range(len(steps_order)))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(x, wins, label='CBRL wins', color='#2ca02c')
    ax.bar(x, ties, bottom=wins, label='Ties', color='#7f7f7f')
    ax.bar(x, losses, bottom=[w + t for w, t in zip(wins, ties)], label='Baseline wins', color='#d62728')

    ax.set_xticks(x, steps_order)
    ax.set_ylabel('Environments')
    ax.set_title('Wins by Step (CBRL vs Baseline)')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, axis='y', linestyle=':', alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)


def main():
    by_env = load_means(SUMMARY_PATH)
    plot_wins_by_step(by_env, STEPS_ORDER, OUT_PATH)


if __name__ == '__main__':
    main()
