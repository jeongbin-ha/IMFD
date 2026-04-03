# IMFD: Implicit Masked Feature Distillation

중간 Layer Feature 마스킹을 통한 Parameter-Free 지식증류 프레임워크

## Project Structure

```
imfd/
├── models/
│   ├── __init__.py
│   ├── resnet_cifar.py      # CIFAR-100용 ResNet (ResNet-20/32/56/110)
│   └── resnet_imagenet.py   # ImageNet용 ResNet (ResNet-18/34/50)
├── distillers/
│   ├── __init__.py
│   ├── vanilla_kd.py        # Vanilla KD (Hinton et al.)
│   ├── mgd.py               # MGD (Yang et al., ECCV 2022) — 공식 코드 기반
│   └── imfd.py              # IMFD (Ours) — 확장성 있는 구현
├── utils/
│   ├── __init__.py
│   ├── trainer.py           # 통합 학습 루프
│   ├── metrics.py           # Top-1/5 accuracy, loss tracking
│   └── logger.py            # 실험 결과 기록
├── configs/
│   └── default.py           # 하이퍼파라미터 기본값
├── experiments/
│   └── 01_cifar100_main.ipynb  # 실험 노트북
└── README.md
```

## Quick Start

```python
# 실험 노트북에서:
from models import get_model
from distillers import get_distiller
from utils.trainer import Trainer

teacher = get_model('resnet56', dataset='cifar100', pretrained=True)
student = get_model('resnet20', dataset='cifar100')
distiller = get_distiller('imfd', teacher=teacher, student=student, mask_stage=2, mask_ratio=0.5)
trainer = Trainer(distiller, dataset='cifar100', epochs=240)
results = trainer.train()
```
