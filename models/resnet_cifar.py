"""
CIFAR-100용 ResNet 구현
- ResNet-20, ResNet-32, ResNet-56, ResNet-110
- CIFAR 전용: 첫 Conv 3x3 stride=1, no max pooling
- 3개 stage, 각 stage에서 feature map 추출 가능

Reference: He et al., "Deep Residual Learning for Image Recognition", 2016
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """
    CIFAR-100용 ResNet.
    3개 stage: stage1(16ch, 32x32), stage2(32ch, 16x16), stage3(64ch, 8x8)
    
    Args:
        block: BasicBlock
        num_blocks: 각 stage의 block 수 리스트 [n, n, n]
        num_classes: 분류 클래스 수
    """

    def __init__(self, block, num_blocks, num_classes=100):
        super().__init__()
        self.in_planes = 16

        # Initial conv (CIFAR 전용: 3x3, stride=1, no pooling)
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 3 stages
        self.stage1 = self._make_layer(block, 16, num_blocks[0], stride=1)   # 32x32, 16ch
        self.stage2 = self._make_layer(block, 32, num_blocks[1], stride=2)   # 16x16, 32ch
        self.stage3 = self._make_layer(block, 64, num_blocks[2], stride=2)   # 8x8, 64ch

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, return_features=False):
        """
        Args:
            x: 입력 이미지 [B, 3, 32, 32]
            return_features: True이면 각 stage의 feature도 반환
            
        Returns:
            return_features=False: logits [B, num_classes]
            return_features=True: (logits, features_dict)
                features_dict = {
                    'stem': stem 출력,
                    'stage1': stage1 출력,
                    'stage2': stage2 출력, 
                    'stage3': stage3 출력 (최종 feature),
                    'pooled': GAP 후 feature
                }
        """
        out = F.relu(self.bn1(self.conv1(x)))
        f_stem = out

        f1 = self.stage1(out)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)

        pooled = self.avgpool(f3)
        pooled = pooled.view(pooled.size(0), -1)
        logits = self.fc(pooled)

        if return_features:
            features = {
                'stem': f_stem,     # [B, 16, 32, 32]
                'stage1': f1,       # [B, 16, 32, 32]
                'stage2': f2,       # [B, 32, 16, 16]
                'stage3': f3,       # [B, 64, 8, 8]
                'pooled': pooled,   # [B, 64]
            }
            return logits, features
        return logits

    def forward_from_stage(self, feat, stage_idx):
        """
        특정 stage 출력부터 나머지 forward를 수행.
        IMFD의 masked path에서 사용.
        
        Args:
            feat: 중간 stage의 feature map
            stage_idx: 시작할 stage 번호 (1, 2, 3)
                       stage_idx=1이면 stage2부터 forward
                       stage_idx=2이면 stage3부터 forward
                       
        Returns:
            최종 stage의 feature map (classifier 전)
        """
        if stage_idx == 1:
            feat = self.stage2(feat)
            feat = self.stage3(feat)
        elif stage_idx == 2:
            feat = self.stage3(feat)
        elif stage_idx == 3:
            pass  # 이미 최종 stage
        else:
            raise ValueError(f"Invalid stage_idx: {stage_idx}. Must be 1, 2, or 3.")
        return feat

    def get_stage_channels(self):
        """각 stage의 출력 채널 수 반환"""
        return {
            'stem': 16,
            'stage1': 16,
            'stage2': 32,
            'stage3': 64,
        }


# ── Factory functions ──

def resnet20(num_classes=100):
    """ResNet-20 for CIFAR (n=3, total layers=6*3+2=20)"""
    return ResNetCIFAR(BasicBlock, [3, 3, 3], num_classes)

def resnet32(num_classes=100):
    """ResNet-32 for CIFAR (n=5, total layers=6*5+2=32)"""
    return ResNetCIFAR(BasicBlock, [5, 5, 5], num_classes)

def resnet56(num_classes=100):
    """ResNet-56 for CIFAR (n=9, total layers=6*9+2=56)"""
    return ResNetCIFAR(BasicBlock, [9, 9, 9], num_classes)

def resnet110(num_classes=100):
    """ResNet-110 for CIFAR (n=18, total layers=6*18+2=110)"""
    return ResNetCIFAR(BasicBlock, [18, 18, 18], num_classes)


if __name__ == "__main__":
    # Quick test
    model = resnet56(num_classes=100)
    x = torch.randn(2, 3, 32, 32)
    logits, feats = model(x, return_features=True)
    print(f"ResNet-56 for CIFAR-100:")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Logits: {logits.shape}")
    for name, f in feats.items():
        if isinstance(f, torch.Tensor):
            print(f"  {name}: {f.shape}")
