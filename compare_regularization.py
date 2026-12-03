import csv
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch

from data import ROOT
from model import CNN
from train import REGULARIZATION, REGULARIZATION_EPOCHS

OUTPUT = ROOT / 'outputs' / 'regularization'
LABELS = ('A3 only', 'Dropout', 'Weight decay', 'ReduceLROnPlateau', 'Weight decay + scheduler')


def main():
    results = []
    fig_acc, ax_acc = plt.subplots(figsize=(9, 5))
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
    for group, label in zip(REGULARIZATION, LABELS):
        run = OUTPUT / group
        with (run / 'history.csv').open(encoding='utf-8') as f:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
        epochs = [int(row['epoch']) for row in rows]
        if epochs != list(range(1, REGULARIZATION_EPOCHS + 1)) or not all(
            math.isfinite(v) for row in rows for v in row.values()
        ):
            raise ValueError(f'{group} 的逐轮记录不完整或含非有限值')
        best = max(rows, key=lambda row: row['val_accuracy'])
        last = rows[-1]
        config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
        checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        if (int(best['epoch']) != checkpoint['epoch'] or checkpoint['epoch'] != summary['best_epoch']
                or best['val_accuracy'] != checkpoint['val_accuracy']
                or checkpoint['val_accuracy'] != summary['best_val_accuracy']
                or checkpoint['config'] != config or config['regularization'] != group
                or config['smoke']):
            raise ValueError(f'{group} 的最优记录、权重和配置不一致')
        model = CNN(dropout=config['dropout'])
        model.load_state_dict(checkpoint['model'])
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if parameters != config['parameter_count'] or parameters != summary['parameter_count']:
            raise ValueError(f'{group} 参数量不一致')

        baseline = results[0]['best_val_accuracy'] if results else best['val_accuracy']
        results.append(dict(
            group=group, strategy=label, best_epoch=int(best['epoch']),
            best_val_accuracy=best['val_accuracy'], val_loss_at_best=best['val_loss'],
            delta_accuracy_pp=round(100 * (best['val_accuracy'] - baseline), 4),
            final_train_loss=last['train_loss'], final_train_accuracy=last['train_accuracy'],
            final_val_loss=last['val_loss'], final_val_accuracy=last['val_accuracy'],
            final_learning_rate=last['learning_rate'], parameter_count=parameters,
            total_seconds=summary['total_seconds'],
        ))
        ax_acc.plot(epochs, [row['val_accuracy'] for row in rows], label=f'{group}: {label}')
        ax_loss.plot(epochs, [row['val_loss'] for row in rows], label=f'{group}: {label}')
        if group == 'B3':
            changes = [row for previous, row in zip(rows, rows[1:])
                       if row['learning_rate'] != previous['learning_rate']]
            with (OUTPUT / 'B3_learning_rate.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['effective_epoch', 'learning_rate'])
                writer.writerows((int(row['epoch']), row['learning_rate']) for row in [rows[0], *changes])

    with (OUTPUT / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    accuracy = {row['group']: row['best_val_accuracy'] for row in results}
    interaction = 100 * (accuracy['B4'] - accuracy['B2'] - accuracy['B3'] + accuracy['B0'])
    print(f'B4 interaction: {interaction:+.2f} percentage points')

    ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for fig, ax, metric in [(fig_acc, ax_acc, 'Accuracy'), (fig_loss, ax_loss, 'Loss')]:
        ax.set(title=f'Validation {metric.lower()} by optimization strategy',
               xlabel='Epoch', ylabel=f'Validation {metric}')
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / f'val_{metric.lower()}.png', dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis('off')
    ax.set_title('Best validation accuracy by optimization strategy', pad=10)
    table = ax.table(
        cellText=[[r['group'], r['strategy'], r['best_epoch'], f"{r['best_val_accuracy']:.2%}",
                   f"{r['delta_accuracy_pp']:+.2f}"] for r in results],
        colLabels=['Group', 'Strategy', 'Best epoch', 'Best val. accuracy', 'Change vs B0 (pp)'],
        colWidths=[0.10, 0.28, 0.14, 0.23, 0.25], cellLoc='center', loc='center',
    )
    table.scale(1, 1.55)
    for column in range(5):
        table[0, column].set_facecolor('#e6eef7')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'best_accuracy.png', dpi=220)
    plt.close(fig)
    print(f'Comparison saved to {OUTPUT}')


if __name__ == '__main__':
    main()
