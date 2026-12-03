from copy import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 128
AUGMENTATIONS = ('A0', 'A1', 'A2', 'A3', 'A4')


def load_data(augmentation='A0'):
    """只读取本地数据，固定划分和训练集打乱顺序。"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    original = datasets.CIFAR10(ROOT / 'data', train=True,
                                transform=transform, download=False)
    test = datasets.CIFAR10(ROOT / 'data', train=False,
                            transform=transform, download=False)
    train, val = random_split(original, [40000, 10000],
                             generator=torch.Generator().manual_seed(SEED))
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f'未知增强方案：{augmentation}')
    if augmentation != 'A0':
        operations = []
        if augmentation in ('A2', 'A3', 'A4'):
            operations.append(transforms.RandomCrop(32, padding=4))
        if augmentation in ('A1', 'A3', 'A4'):
            operations.append(transforms.RandomHorizontalFlip(p=0.5))
        if augmentation == 'A4':
            operations.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
        # 训练与验证共享原始图像和标签，各自使用独立的 transform。
        train.dataset = copy(original)
        train.dataset.transform = transforms.Compose(operations + transform.transforms)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED), num_workers=0)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def main():
    loaders = load_data()
    train, val = (loader.dataset for loader in loaders[:2])
    assert set(train.indices).isdisjoint(val.indices)
    assert set(train.indices) | set(val.indices) == set(range(50000))
    repeated = load_data()
    assert train.indices == repeated[0].dataset.indices
    assert val.indices == repeated[1].dataset.indices
    for name, loader in zip(['train', 'val', 'test'], loaders):
        images, labels = next(iter(loader))
        assert images.shape == (BATCH_SIZE, 3, 32, 32)
        assert images.dtype == torch.float32 and labels.dtype == torch.int64
        assert torch.isfinite(images).all() and images.min() >= -1 and images.max() <= 1
        dataset = loader.dataset
        targets = (torch.tensor(dataset.dataset.targets)[dataset.indices]
                   if hasattr(dataset, 'indices') else torch.tensor(dataset.targets))
        assert targets.min() == 0 and targets.max() == 9
        print(f'{name}: n={len(dataset)}, batches={len(loader)}, '
              f'images={tuple(images.shape)}, labels={tuple(labels.shape)}, '
              f'label range={targets.min().item()}..{targets.max().item()}, '
              f'pixel range={images.min().item():.3f}..{images.max().item():.3f}')
        if name == 'train':
            other_images, other_labels = next(iter(repeated[0]))
            assert torch.equal(images, other_images) and torch.equal(labels, other_labels)
    # 展示训练子集每类两张，反归一化后绘图，不消费训练加载器。
    classes = train.dataset.classes
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    counts = [0] * 10
    for index in train.indices:
        label = train.dataset.targets[index]
        if counts[label] == 2:
            continue
        image, _ = train.dataset[index]
        ax = axes[counts[label], label]
        ax.imshow((image * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))
        ax.set_title(classes[label])
        ax.axis('off')
        counts[label] += 1
        if min(counts) == 2:
            break
    output = ROOT / 'figures'
    output.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(output / 'cifar10_samples.png', dpi=160)
    plt.close(fig)
    print('PASS: split coverage, no overlap, reproducible split/batch; figures/cifar10_samples.png')


if __name__ == '__main__':
    main()
