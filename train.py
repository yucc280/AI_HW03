import argparse
import csv
import json
import math
import random
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from data import AUGMENTATIONS, BATCH_SIZE, ROOT, SEED, load_data
from model import CNN

EPOCHS = 30
LEARNING_RATE = 0.001
DEVICE = 'cpu'
THREADS = 4
REGULARIZATION_EPOCHS = 50
REGULARIZATION = {
    'B0': {},
    'B1': {'dropout': 0.3},
    'B2': {'weight_decay': 1e-4},
    'B3': {'scheduler': {'mode': 'min', 'patience': 3, 'factor': 0.5}},
}
REGULARIZATION['B4'] = REGULARIZATION['B2'] | REGULARIZATION['B3']


def run_epoch(model, batches, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in batches:
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise RuntimeError('损失出现非有限值')
            if training:
                loss.backward()
                optimizer.step()

            # 按样本数累计，末批次与完整批次使用相同的样本权重
            total_loss += batch_loss * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser(description='CPU CIFAR-10 基础训练与验证')
    parser.add_argument('--smoke', action='store_true', help='仅运行一个训练和验证批次')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--augmentation', choices=AUGMENTATIONS, default='A0')
    parser.add_argument('--regularization', choices=REGULARIZATION,
                        help='B0～B4 固定使用 A3，正式训练 50 轮')
    args = parser.parse_args()
    default_dir = 'baseline_smoke' if args.smoke else 'baseline'
    if args.augmentation != 'A0':
        name = args.augmentation + ('_smoke' if args.smoke else '')
        default_dir = Path('augmentation') / name
    if args.regularization:
        if args.augmentation not in ('A0', 'A3'):
            parser.error('B0～B4 固定使用 A3 数据增强')
        args.augmentation = 'A3'
        name = args.regularization + ('_smoke' if args.smoke else '')
        default_dir = Path('regularization') / name
    output = args.output_dir or ROOT / 'outputs' / default_dir
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'输出目录已存在，请指定新的 --output-dir：{output}')

    started = perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(THREADS)

    train_loader, val_loader, _ = load_data(args.augmentation)
    assert (len(train_loader.dataset), len(val_loader.dataset)) == (40000, 10000)
    assert train_loader.batch_size == val_loader.batch_size == BATCH_SIZE
    print(f'CPU | {args.regularization or args.augmentation} | {args.augmentation} '
          f'| train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, '
          f'batch_size={BATCH_SIZE} | 输出目录：{output}', flush=True)
    options = REGULARIZATION.get(args.regularization, {})
    dropout = options.get('dropout', 0.0)
    weight_decay = options.get('weight_decay', 0.0)
    scheduler_options = options.get('scheduler')
    model = CNN(dropout=dropout).to(DEVICE)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_options)
                 if scheduler_options else None)
    criterion = nn.CrossEntropyLoss()
    epochs = 1 if args.smoke else (REGULARIZATION_EPOCHS if args.regularization else EPOCHS)
    config = dict(seed=SEED, epochs=epochs, batch_size=BATCH_SIZE,
                  learning_rate=LEARNING_RATE, optimizer='Adam', loss='CrossEntropyLoss',
                  device=DEVICE, threads=THREADS, smoke=args.smoke,
                  torch_version=str(torch.__version__), augmentation=args.augmentation,
                  train_transform=repr(train_loader.dataset.dataset.transform),
                  regularization=args.regularization, dropout=dropout,
                  weight_decay=weight_decay, scheduler=scheduler_options,
                  parameter_count=parameter_count)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    best_accuracy, best_epoch = -1.0, 0
    checkpoint = output / 'best.pt'
    with (output / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_accuracy', 'val_loss',
                         'val_accuracy', 'epoch_seconds', 'learning_rate'])
        for epoch in range(1, epochs + 1):
            epoch_started = perf_counter()
            learning_rate = optimizer.param_groups[0]['lr']
            train_batches, val_batches = train_loader, val_loader
            if args.smoke:
                train_batches = islice(train_loader, 1)
                val_batches = islice(val_loader, 1)
                before = [p.detach().clone() for p in model.parameters()]

            train_loss, train_acc = run_epoch(model, train_batches, criterion, optimizer)
            if args.smoke:
                assert any(not torch.equal(old, p) for old, p in zip(before, model.parameters()))
                assert all(m.training for m in model.modules() if isinstance(m, nn.Dropout))
                after = [p.detach().clone() for p in model.parameters()]
            val_loss, val_acc = run_epoch(model, val_batches, criterion)
            if args.smoke:
                assert all(torch.equal(old, p) for old, p in zip(after, model.parameters()))
                assert not any(m.training for m in model.modules() if isinstance(m, nn.Dropout))

            # 本轮记录实际训练学习率，调度结果从下一轮生效
            if scheduler is not None:
                scheduler.step(val_loss)

            # 准确率相同时保留较早一轮
            if val_acc > best_accuracy:
                best_accuracy, best_epoch = val_acc, epoch
                torch.save(dict(model=model.state_dict(), epoch=epoch,
                                val_accuracy=val_acc, config=config,
                                classes=train_loader.dataset.dataset.classes), checkpoint)
            seconds = perf_counter() - epoch_started
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, seconds, learning_rate])
            f.flush()
            print(f'Epoch {epoch:02d}/{epochs} | train loss={train_loss:.4f}, acc={train_acc:.2%}'
                  f' | val loss={val_loss:.4f}, acc={val_acc:.2%}'
                  f' | lr={learning_rate:.8g} | {seconds:.2f} s', flush=True)

    if args.smoke:
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        restored = CNN(dropout=dropout)
        restored.load_state_dict(saved['model'])
        assert saved['epoch'] == best_epoch and saved['val_accuracy'] == best_accuracy
        assert all(torch.equal(value, restored.state_dict()[name])
                   for name, value in model.state_dict().items())
        assert optimizer.param_groups[0]['weight_decay'] == weight_decay
        if scheduler is not None:
            for _ in range(scheduler.patience + 1):
                scheduler.step(val_loss)
            assert optimizer.param_groups[0]['lr'] == LEARNING_RATE * scheduler.factor
        print('快速检查通过：参数已更新，验证未更新参数，最佳权重可回读。', flush=True)

    total_seconds = perf_counter() - started
    summary = dict(best_epoch=best_epoch, best_val_accuracy=best_accuracy,
                   total_seconds=total_seconds, parameter_count=parameter_count)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'最佳轮次 {best_epoch}，验证准确率 {best_accuracy:.2%}，'
          f'总耗时 {total_seconds:.2f} s', flush=True)


if __name__ == '__main__':
    main()
