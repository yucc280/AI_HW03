import torch
from torch import nn


class CNN(nn.Module):
    """三层卷积、池化后接全连接分类器，输入为 3×32×32。"""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        classifier = [nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU()]
        if dropout:
            classifier.append(nn.Dropout(p=dropout))
        classifier.append(nn.Linear(128, 10))
        self.classifier = nn.Sequential(*classifier)

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == '__main__':
    from data import SEED, load_data

    torch.manual_seed(SEED)
    model = CNN().cpu().eval()
    print(model)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'可训练参数：{parameter_count:,}')

    train_loader, _, _ = load_data()
    real_batch, _ = next(iter(train_loader))
    simulated_batch = torch.randn(128, 3, 32, 32, device='cpu')

    # 仅检查前向传播，关闭梯度记录。
    with torch.inference_mode():
        for name, images in [('模拟输入', simulated_batch), ('真实训练 Batch', real_batch)]:
            assert images.shape == (128, 3, 32, 32)
            logits = model(images)
            assert logits.shape == (128, 10)
            assert logits.device.type == 'cpu' and torch.isfinite(logits).all()
            print(f'{name}：{tuple(images.shape)} -> {tuple(logits.shape)}，CPU，logits 全部有限')
