"""
Model factory.
모든 모델을 통일된 인터페이스로 생성.
"""

from .resnet_cifar import resnet20, resnet32, resnet56, resnet110


CIFAR_MODELS = {
    'resnet20': resnet20,
    'resnet32': resnet32,
    'resnet56': resnet56,
    'resnet110': resnet110,
}


def get_model(name, dataset='cifar100', num_classes=None, **kwargs):
    """
    모델 팩토리 함수.
    
    Args:
        name: 모델 이름 (예: 'resnet56')
        dataset: 데이터셋 이름 (예: 'cifar100', 'imagenet')
        num_classes: 클래스 수 (None이면 dataset에 따라 자동 설정)
        
    Returns:
        모델 인스턴스
    """
    if num_classes is None:
        num_classes = {'cifar100': 100, 'cifar10': 10, 'imagenet': 1000}[dataset]

    if dataset in ('cifar100', 'cifar10'):
        if name not in CIFAR_MODELS:
            raise ValueError(f"Unknown CIFAR model: {name}. Available: {list(CIFAR_MODELS.keys())}")
        return CIFAR_MODELS[name](num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Dataset '{dataset}' not yet supported. Use 'cifar100'.")
