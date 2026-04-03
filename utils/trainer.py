"""
통합 Trainer.
모든 distiller에 대해 동일한 학습/평가 루프 제공.
실험 결과 자동 기록.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


class AverageMeter:
    """Running average tracker"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1, 5)):
    """Top-k accuracy 계산"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def get_cifar100_loaders(batch_size=128, num_workers=4, data_root='./data'):
    """CIFAR-100 데이터 로더"""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    train_set = torchvision.datasets.CIFAR100(data_root, train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR100(data_root, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


class Trainer:
    """
    통합 학습 관리자.
    
    Args:
        distiller: distiller 인스턴스 (VanillaKD, MGD, IMFD) 또는 None(단독 학습)
        model: distiller 없이 단독 학습할 모델 (distiller=None일 때)
        dataset: 'cifar100'
        epochs: 학습 에폭 수
        batch_size: 배치 크기
        lr: 초기 학습률
        momentum: SGD momentum
        weight_decay: weight decay
        lr_schedule: 'multistep' | 'cosine'
        milestones: multistep일 때 lr 감소 에폭 리스트
        save_dir: 결과 저장 디렉토리
        device: 'cuda' | 'cpu'
    """

    def __init__(self, distiller=None, model=None, dataset='cifar100',
                 epochs=240, batch_size=128, lr=0.1, momentum=0.9,
                 weight_decay=5e-4, lr_schedule='multistep',
                 milestones=None, save_dir='./results', device=None):

        self.distiller = distiller
        self.model = model  # 단독 학습용
        self.dataset = dataset
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.save_dir = save_dir

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 데이터 로더
        if dataset == 'cifar100':
            self.train_loader, self.test_loader = get_cifar100_loaders(batch_size)
        else:
            raise ValueError(f"Dataset '{dataset}' not supported yet.")

        # 모델 to device
        if self.distiller is not None:
            self.distiller = self.distiller.to(self.device)
            params = self.distiller.get_learnable_parameters()
        else:
            self.model = self.model.to(self.device)
            params = list(self.model.parameters())

        # Optimizer
        self.optimizer = optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

        # LR Scheduler
        if milestones is None:
            milestones = [150, 180, 210]
        if lr_schedule == 'multistep':
            self.scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=milestones, gamma=0.1)
        elif lr_schedule == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)

        # Logging
        self.history = {
            'train_loss': [], 'train_acc1': [], 'train_acc5': [],
            'test_loss': [], 'test_acc1': [], 'test_acc5': [],
            'lr': [], 'epoch_time': [],
            'extra_losses': [],  # distiller별 추가 loss 기록
        }
        self.best_acc1 = 0.0

    def _train_epoch(self, epoch):
        """한 에폭 학습"""
        if self.distiller is not None:
            self.distiller.student.train()
        else:
            self.model.train()

        loss_meter = AverageMeter()
        acc1_meter = AverageMeter()
        acc5_meter = AverageMeter()
        extra_losses = {}

        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()

            if self.distiller is not None:
                result = self.distiller(inputs, targets)
                loss = result['loss']
                logits = result['logits_student']
                # 추가 loss 기록
                for k, v in result.items():
                    if k.startswith('loss_') and k != 'loss':
                        if k not in extra_losses:
                            extra_losses[k] = AverageMeter()
                        extra_losses[k].update(v)
            else:
                logits = self.model(inputs)
                loss = nn.functional.cross_entropy(logits, targets)

            loss.backward()
            self.optimizer.step()

            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            loss_meter.update(loss.item(), inputs.size(0))
            acc1_meter.update(acc1, inputs.size(0))
            acc5_meter.update(acc5, inputs.size(0))

        return {
            'loss': loss_meter.avg,
            'acc1': acc1_meter.avg,
            'acc5': acc5_meter.avg,
            'extra': {k: v.avg for k, v in extra_losses.items()},
        }

    @torch.no_grad()
    def _evaluate(self):
        """테스트셋 평가"""
        if self.distiller is not None:
            self.distiller.student.eval()
            model = self.distiller.student
        else:
            self.model.eval()
            model = self.model

        loss_meter = AverageMeter()
        acc1_meter = AverageMeter()
        acc5_meter = AverageMeter()

        for inputs, targets in self.test_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, targets)

            acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
            loss_meter.update(loss.item(), inputs.size(0))
            acc1_meter.update(acc1, inputs.size(0))
            acc5_meter.update(acc5, inputs.size(0))

        return {'loss': loss_meter.avg, 'acc1': acc1_meter.avg, 'acc5': acc5_meter.avg}

    def train(self, verbose=True):
        """
        전체 학습 루프.
        
        Returns:
            dict: 최종 결과 요약
        """
        print(f"Training on {self.device} | Epochs: {self.epochs} | Dataset: {self.dataset}")
        if self.distiller is not None and hasattr(self.distiller, 'get_config'):
            print(f"Config: {self.distiller.get_config()}")
        print("-" * 70)

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_result = self._train_epoch(epoch)
            test_result = self._evaluate()
            self.scheduler.step()

            epoch_time = time.time() - t0

            # Logging
            self.history['train_loss'].append(train_result['loss'])
            self.history['train_acc1'].append(train_result['acc1'])
            self.history['train_acc5'].append(train_result['acc5'])
            self.history['test_loss'].append(test_result['loss'])
            self.history['test_acc1'].append(test_result['acc1'])
            self.history['test_acc5'].append(test_result['acc5'])
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
            self.history['epoch_time'].append(epoch_time)
            self.history['extra_losses'].append(train_result.get('extra', {}))

            # Best model tracking
            if test_result['acc1'] > self.best_acc1:
                self.best_acc1 = test_result['acc1']

            # Print
            if verbose and (epoch % 10 == 0 or epoch <= 5 or epoch == self.epochs):
                extra_str = ""
                if train_result.get('extra'):
                    extra_str = " | " + " ".join(
                        f"{k}: {v:.4f}" for k, v in train_result['extra'].items()
                    )
                print(f"Epoch {epoch:3d}/{self.epochs} | "
                      f"Train: {train_result['acc1']:.2f}% | "
                      f"Test: {test_result['acc1']:.2f}% (best: {self.best_acc1:.2f}%) | "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.4f} | "
                      f"Time: {epoch_time:.1f}s{extra_str}")

        # Summary
        summary = {
            'best_test_acc1': self.best_acc1,
            'final_test_acc1': self.history['test_acc1'][-1],
            'final_test_acc5': self.history['test_acc5'][-1],
            'total_time': sum(self.history['epoch_time']),
            'history': self.history,
        }

        print("=" * 70)
        print(f"Training complete! Best Test Acc@1: {self.best_acc1:.2f}%")
        print(f"Total time: {summary['total_time']/60:.1f} min")

        return summary

    def save_results(self, name, extra_info=None):
        """실험 결과를 JSON으로 저장"""
        os.makedirs(self.save_dir, exist_ok=True)
        result = {
            'name': name,
            'best_test_acc1': self.best_acc1,
            'final_test_acc1': self.history['test_acc1'][-1] if self.history['test_acc1'] else 0,
            'epochs': self.epochs,
            'lr': self.lr,
            'batch_size': self.batch_size,
            'history': self.history,
        }
        if extra_info:
            result.update(extra_info)

        path = os.path.join(self.save_dir, f"{name}.json")
        with open(path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {path}")
        return path

    def save_model(self, name):
        """모델 체크포인트 저장"""
        os.makedirs(self.save_dir, exist_ok=True)
        if self.distiller is not None:
            state = self.distiller.student.state_dict()
        else:
            state = self.model.state_dict()
        path = os.path.join(self.save_dir, f"{name}.pth")
        torch.save(state, path)
        print(f"Model saved to {path}")
        return path
