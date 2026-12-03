import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_history(output_dir):
    with (output_dir / 'history.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    epochs = [int(row['epoch']) for row in rows]
    if not epochs or epochs != list(range(1, len(rows) + 1)):
        raise ValueError('训练记录必须从第 1 轮开始并连续排列')
    metrics = {key: [float(row[key]) for row in rows]
               for key in ('train_loss', 'val_loss', 'train_accuracy', 'val_accuracy')}
    if not all(math.isfinite(value) for series in metrics.values() for value in series):
        raise ValueError('训练记录包含非有限数值')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, label in zip(axes, ('loss', 'accuracy'), ('Loss', 'Accuracy')):
        ax.plot(epochs, metrics[f'train_{metric}'], label='Training', marker='o', ms=3)
        ax.plot(epochs, metrics[f'val_{metric}'], label='Validation', marker='s', ms=3)
        ax.set(title=f'Training and validation {label.lower()}', xlabel='Epoch', ylabel=label)
        ax.grid(alpha=0.25)

    # 与训练脚本一致，准确率并列时取最早一轮。
    best_index = max(range(len(rows)), key=metrics['val_accuracy'].__getitem__)
    best_epoch = epochs[best_index]
    best_accuracy = metrics['val_accuracy'][best_index]
    axes[1].axvline(best_epoch, color='0.4', linestyle='--', linewidth=1,
                    label=f'Best validation: epoch {best_epoch}, {best_accuracy:.2%}')
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    path = output_dir / 'curves.png'
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f'{len(rows)} 轮，最佳验证准确率 {best_accuracy:.2%}（第 {best_epoch} 轮）')
    print(f'图表已保存：{path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'outputs' / 'baseline',
                        help='包含 history.csv 的目录，曲线保存至同一目录')
    plot_history(parser.parse_args().output_dir)
