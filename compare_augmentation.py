import csv
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch

from data import AUGMENTATIONS, ROOT, SEED, load_data
from train import EPOCHS

OUTPUT = ROOT / 'outputs' / 'augmentation'
LABELS = ('None', 'Flip', 'Crop', 'Crop + Flip', 'Crop + Flip + ColorJitter')


def plot_examples():
    fig, axes = plt.subplots(1, len(AUGMENTATIONS), figsize=(11, 2.6))
    for ax, group, label in zip(axes, AUGMENTATIONS, LABELS):
        train, _, _ = load_data(group)
        torch.manual_seed(SEED + 1)
        image, target = train.dataset[0]
        ax.imshow((image * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1), interpolation='nearest')
        ax.set_title(f'{group}: {label}', fontsize=9)
        ax.axis('off')
    fig.suptitle(f'Same training image: {train.dataset.dataset.classes[target]}')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'augmentation_examples.png', dpi=200)
    plt.close(fig)


def main():
    results = []
    fig_acc, ax_acc = plt.subplots(figsize=(9, 5))
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
    for group, label in zip(AUGMENTATIONS, LABELS):
        run = ROOT / 'outputs' / 'baseline' if group == 'A0' else OUTPUT / group
        with (run / 'history.csv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        epochs = [int(row['epoch']) for row in rows]
        accuracies = [float(row['val_accuracy']) for row in rows]
        losses = [float(row['val_loss']) for row in rows]
        if epochs != list(range(1, EPOCHS + 1)) or not all(map(math.isfinite, accuracies + losses)):
            raise ValueError(f'{group} 的逐轮记录不完整或含非有限值')
        best = max(range(EPOCHS), key=accuracies.__getitem__)
        summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
        if (epochs[best], accuracies[best]) != (summary['best_epoch'], summary['best_val_accuracy']):
            raise ValueError(f'{group} 的最佳轮次或准确率与训练摘要不一致')
        baseline = results[0]['best_val_accuracy'] if results else accuracies[best]
        results.append(dict(group=group, strategy=label, best_epoch=epochs[best],
                            best_val_accuracy=accuracies[best], val_loss_at_best=losses[best],
                            delta_accuracy_pp=round(100 * (accuracies[best] - baseline), 4),
                            total_seconds=summary['total_seconds']))
        ax_acc.plot(epochs, accuracies, label=f'{group}: {label}')
        ax_loss.plot(epochs, losses, label=f'{group}: {label}')

    with (OUTPUT / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for fig, ax, metric in [(fig_acc, ax_acc, 'Accuracy'), (fig_loss, ax_loss, 'Loss')]:
        ax.set(title=f'Validation {metric.lower()} by augmentation strategy',
               xlabel='Epoch', ylabel=f'Validation {metric}')
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / f'val_{metric.lower()}.png', dpi=220)
        plt.close(fig)
    plot_examples()
    print(f'Comparison saved to {OUTPUT}')


if __name__ == '__main__':
    main()
