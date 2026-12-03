import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import SequentialSampler

from data import ROOT, SEED, load_data
from evaluate import CHECKPOINT, load_checkpoint
from model import CNN

OUTPUT = ROOT / 'outputs' / 'analysis'
B4 = ROOT / 'outputs' / 'regularization' / 'B4'
FOCUS_CLASSES = ('cat', 'dog', 'deer')


def predict(models, loader, class_count):
    batches = [[], []]
    labels = []
    with torch.inference_mode():
        for images, targets in loader:
            labels.append(targets)
            for model, predictions in zip(models, batches):
                logits = model(images)
                if logits.shape != (len(targets), class_count) or not torch.isfinite(logits).all():
                    raise RuntimeError('预测维度或数值异常')
                predictions.append(logits.softmax(dim=1))
    return torch.cat(labels), [torch.cat(batch) for batch in batches]


def grad_cam(model, image, target):
    layer = [m for m in model.features if isinstance(m, nn.Conv2d)][-1]
    activations = []
    handle = layer.register_forward_hook(lambda _layer, _inputs, output: activations.append(output))
    try:
        with torch.enable_grad():
            score = model(image.unsqueeze(0))[0, target]
            activation, = activations
            gradient, = torch.autograd.grad(score, activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heat = (weights * activation).sum(dim=1, keepdim=True).relu().detach()
    finally:
        handle.remove()

    resolution = list(heat.shape[-2:])
    heat = F.interpolate(heat, size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
    if not torch.isfinite(heat).all():
        raise RuntimeError('Grad-CAM 出现非有限值')
    maximum = heat.max().item()
    return (heat / maximum if maximum else heat).numpy(), resolution, maximum == 0


def select_cases(targets, predictions, masks, classes):
    original, improved = [probs.argmax(dim=1) for probs in predictions]
    picks = {'corrected': [], 'both_wrong': []}
    for name in FOCUS_CLASSES:
        label = classes.index(name)
        corrected = masks['corrected'] & (targets == label)
        persistent = masks['both_wrong'] & (targets == label)
        # 猫狗优先选互判；鹿及不足的类别选候选中最常见的误判方向。
        for group, available, count in [('corrected', corrected, 2), ('both_wrong', persistent, 1)]:
            candidates = available.nonzero(as_tuple=True)[0]
            if not len(candidates):
                continue
            if name in ('cat', 'dog'):
                wrong_class = classes.index('dog' if name == 'cat' else 'cat')
            else:
                wrong_class = int(torch.bincount(original[candidates]).argmax())
            preferred = available & (original == wrong_class)
            if group == 'both_wrong':
                preferred &= improved == wrong_class
            preferred_indices = preferred.nonzero(as_tuple=True)[0]
            if len(preferred_indices) >= count:
                candidates = preferred_indices
            count = min(count, len(candidates))
            positions = [len(candidates) * k // (count + 1) for k in range(1, count + 1)]
            picks[group].extend(candidates[positions].tolist())
    return picks


def plot_cases(group, indices, dataset, models, probabilities, output_dir):
    fig, axes = plt.subplots(len(indices), 3, figsize=(7.5, 1.95 * len(indices)), squeeze=False)
    fig.suptitle(f'{group.replace("_", " ").capitalize()} | Grad-CAM target: true class')
    records = []
    for index, row in zip(indices, axes):
        image, label = dataset[index]
        true_name = dataset.classes[label]
        original = dataset.data[index]
        row[0].imshow(original, interpolation='nearest')
        row[0].set_title(f'#{index} | True: {true_name}', fontsize=10)
        record = dict(index=index, true_class=true_name, grad_cam_target=true_name, outcome=group)
        for ax, name, model, probs in zip(row[1:], ('original', 'B4'), models, probabilities):
            confidence, predicted = probs[index].max(dim=0)
            predicted_name = dataset.classes[predicted.item()]
            heat, resolution, empty = grad_cam(model, image, label)
            ax.imshow(original, interpolation='nearest')
            ax.imshow(heat, cmap='jet', vmin=0, vmax=1, alpha=heat * 0.6)
            caption = f'{name}: {predicted_name} ({confidence.item():.1%})'
            if empty:
                caption += '\nNo positive activation'
            ax.set_title(caption, fontsize=10)
            record[name] = dict(predicted_class=predicted_name, confidence=confidence.item(),
                                true_class_probability=probs[index, label].item(),
                                cam_resolution=resolution, empty_cam=empty)
        for ax in row:
            ax.axis('off')
        records.append(record)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(output_dir / f'grad_cam_{group}.png', dpi=200)
    plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description='配对预测统计与 Grad-CAM')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    output = parser.parse_args().output_dir
    if output.exists():
        parser.error(f'结果目录已存在：{output}')
    torch.manual_seed(SEED)
    checkpoints = [load_checkpoint(path) for path in (CHECKPOINT, B4 / 'best.pt')]
    torch.set_num_threads(checkpoints[0]['config']['threads'])
    models = []
    for checkpoint in checkpoints:
        model = CNN(dropout=checkpoint['config'].get('dropout', 0.0)).cpu()
        model.load_state_dict(checkpoint['model'])
        models.append(model.eval())

    _, _, loader = load_data()
    dataset = loader.dataset
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last or len(dataset) != 10000:
        raise RuntimeError('需按索引顺序遍历完整测试集')
    if any(checkpoint['classes'] != dataset.classes for checkpoint in checkpoints):
        raise RuntimeError('模型与数据集类别顺序不一致')
    print('开始在 CPU 上对 10,000 张测试图片进行配对推理。', flush=True)
    targets, probabilities = predict(models, loader, len(dataset.classes))
    if not targets.tolist() == dataset.targets:
        raise RuntimeError('读取的标签顺序与测试集索引不一致')
    original, improved = [probs.argmax(dim=1) for probs in probabilities]
    original_ok, improved_ok = original == targets, improved == targets
    masks = dict(both_correct=original_ok & improved_ok, corrected=~original_ok & improved_ok,
                 regressed=original_ok & ~improved_ok, both_wrong=~original_ok & ~improved_ok)
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    net = counts['corrected'] - counts['regressed']
    if sum(counts.values()) != len(dataset) or net != int(improved_ok.sum()) - int(original_ok.sum()):
        raise RuntimeError(f'预测变化计数不一致：{counts}')

    per_class = {name: {key: int((mask & (targets == i)).sum()) for key, mask in masks.items()}
                 for i, name in enumerate(dataset.classes)}
    cat_dog = {}
    for true_name, wrong_name in [('cat', 'dog'), ('dog', 'cat')]:
        true, wrong = dataset.classes.index(true_name), dataset.classes.index(wrong_name)
        original_pair, b4_pair = ((targets == true) & (pred == wrong) for pred in (original, improved))
        cat_dog[f'{true_name}_as_{wrong_name}'] = dict(
            original=int(original_pair.sum()), B4=int(b4_pair.sum()),
            persisted=int((original_pair & b4_pair).sum()),
            B4_corrected=int((original_pair & improved_ok).sum()),
            new_to_direction=int((~original_pair & b4_pair).sum()),
        )

    stats = dict(total=len(targets), checkpoint_epochs=[c['epoch'] for c in checkpoints],
                 overall=counts, net_correct_change=net,
                 per_class=per_class, cat_dog_confusions=cat_dog)
    picks = select_cases(targets, probabilities, masks, dataset.classes)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for group, indices in picks.items():
        if indices:
            records.extend(plot_cases(group, indices, dataset, models, probabilities, output))
    (output / 'prediction_changes.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    (output / 'selected_cases.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(dict(overall=counts, cat_dog=cat_dog, selected_indices=picks), indent=2))
    print(f'结果保存至：{output}')


if __name__ == '__main__':
    main()
