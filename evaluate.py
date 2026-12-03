import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from data import ROOT, SEED, load_data
from model import CNN

BASELINE_DIR = ROOT / 'outputs' / 'baseline'
CHECKPOINT = BASELINE_DIR / 'best.pt'
OUTPUT = BASELINE_DIR / 'test'
PAIR_COUNT = 4
EXAMPLES_PER_PAIR = 3


def plot_confusion_matrix(matrix, classes, output):
    fig, ax = plt.subplots(figsize=(8.5, 7))
    heatmap = ax.imshow(matrix.numpy(), cmap='Blues')
    fig.colorbar(heatmap, ax=ax, label='Image count')
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel='Predicted class', ylabel='True class',
           title='CIFAR-10 test confusion matrix')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    threshold = matrix.max().item() / 2
    for row, values in enumerate(matrix.tolist()):
        for col, count in enumerate(values):
            ax.text(col, row, str(count), ha='center', va='center',
                    color='white' if count > threshold else 'black', fontsize=9)
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=200)
    plt.close(fig)


def plot_errors(dataset, classes, pairs, errors, output):
    fig, axes = plt.subplots(len(pairs), EXAMPLES_PER_PAIR,
                             figsize=(7, 2.05 * len(pairs)), squeeze=False)
    records = []
    for row, (true, pred) in enumerate(pairs):
        indices = errors[true, pred]
        # 在该类别对的错误序列中均匀取样，固定选样规则。
        positions = torch.linspace(0, len(indices) - 1,
                                   min(EXAMPLES_PER_PAIR, len(indices))).round().int()
        for ax in axes[row]:
            ax.axis('off')
        for ax, position in zip(axes[row], positions.tolist()):
            index = indices[position]
            ax.imshow(dataset.data[index], interpolation='nearest')
            ax.set_title(f'True: {classes[true]}\nPred: {classes[pred]}', fontsize=10)
            records.append(dict(test_index=index, true=classes[true], predicted=classes[pred]))
    fig.suptitle('Examples from the most frequent test errors')
    fig.tight_layout()
    fig.savefig(output / 'misclassified.png', dpi=200)
    plt.close(fig)
    return records


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint.get('config', {})
    epoch = checkpoint.get('epoch')
    epochs = config.get('epochs')
    accuracy = checkpoint.get('val_accuracy')
    if (config.get('smoke') is not False or type(epoch) is not int
            or type(epochs) is not int or not 1 <= epoch <= epochs
            or not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 1):
        raise RuntimeError('权重必须包含正式训练的轮次、总轮次和验证准确率')
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description='在独立测试集上评估训练权重')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.checkpoint.resolve() != CHECKPOINT.resolve() and args.output_dir.resolve() == OUTPUT:
        parser.error('使用其他权重时请用 --output-dir 指定独立的评估目录')
    checkpoint = load_checkpoint(args.checkpoint)
    output = args.output_dir
    torch.manual_seed(SEED)
    torch.set_num_threads(checkpoint['config']['threads'])
    model = CNN(dropout=checkpoint['config'].get('dropout', 0.0)).cpu()
    model.load_state_dict(checkpoint['model'])
    model.eval()

    _, _, loader = load_data()
    dataset = loader.dataset
    classes = dataset.classes
    if len(dataset) != 10000 or len(classes) != 10 or classes != checkpoint['classes']:
        raise RuntimeError('测试集规模或类别顺序与预期不符')
    size = len(classes)
    matrix = torch.zeros(size, size, dtype=torch.int64)
    errors = {}
    offset = 0
    print(f'已加载第 {checkpoint["epoch"]} 轮权重，开始在 CPU 上评估 {len(dataset)} 张图片。',
          flush=True)
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images)
            if logits.shape != (len(labels), size) or not torch.isfinite(logits).all():
                raise RuntimeError(f'预测输出异常：{tuple(logits.shape)}')
            if offset == 0:
                print(f'首批输出形状：{tuple(logits.shape)}', flush=True)
            predicted = logits.argmax(dim=1)
            # 用真实标签作为行、预测标签作为列，批量累计计数。
            matrix += torch.bincount(labels * size + predicted,
                                     minlength=size * size).reshape(size, size)
            # 阶段一的测试 DataLoader 按数据集顺序读取。
            for index, (true, pred) in enumerate(zip(labels.tolist(), predicted.tolist()), offset):
                if true != pred:
                    errors.setdefault((true, pred), []).append(index)
            offset += len(labels)

    counts = matrix.sum(dim=1).tolist()
    correct = matrix.diag().tolist()
    if offset != len(dataset) or sum(counts) != offset or counts != [1000] * size:
        raise RuntimeError('测试集样本计数异常')
    pairs = sorted(errors, key=lambda pair: (-len(errors[pair]), pair))[:PAIR_COUNT]
    accuracy = sum(correct) / offset
    metrics = dict(
        checkpoint=(args.checkpoint.resolve().relative_to(ROOT).as_posix()
                    if args.checkpoint.resolve().is_relative_to(ROOT) else str(args.checkpoint.resolve())),
        checkpoint_epoch=checkpoint['epoch'],
        total=offset, correct=sum(correct), accuracy=accuracy,
        per_class={name: dict(correct=hits, total=total, accuracy=hits / total)
                   for name, hits, total in zip(classes, correct, counts)},
        top_confusions=[dict(true=classes[true], predicted=classes[pred],
                             count=len(errors[true, pred])) for true, pred in pairs],
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with (output / 'confusion_matrix.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['true/predicted', *classes])
        writer.writerows(zip(classes, *matrix.T.tolist()))
    plot_confusion_matrix(matrix, classes, output)
    records = plot_errors(dataset, classes, pairs, errors, output) if pairs else []
    (output / 'misclassified.json').write_text(json.dumps(records, indent=2), encoding='utf-8')

    print(f'总体测试准确率：{accuracy:.2%}（{sum(correct)}/{offset}）')
    for name, values in metrics['per_class'].items():
        print(f'{name:>10}: {values["accuracy"]:.2%}')
    for item in metrics['top_confusions']:
        print(f'{item["true"]} -> {item["predicted"]}: {item["count"]}')
    print(f'输出目录：{output}')


if __name__ == '__main__':
    main()
