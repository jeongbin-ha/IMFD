"""
Masked Generative Distillation (Yang et al., ECCV 2022)
공식 구현 참고: https://github.com/yzd-v/MGD

핵심:
1. Student의 최종 feature를 1x1 Conv로 teacher 채널에 맞춤
2. 랜덤 spatial mask로 student feature 마스킹
3. Lightweight generation module로 teacher feature 복원
4. L_MSE로 복원 품질 학습

L = L_task + lambda_mgd * L_MGD
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MGD(nn.Module):
    """
    MGD: Masked Generative Distillation.
    
    Args:
        teacher: pretrained teacher model (frozen)
        student: student model to train
        teacher_channels: teacher 최종 feature 채널 수
        student_channels: student 최종 feature 채널 수
        mask_ratio: 마스킹 비율 (default: 0.5)
        lambda_mgd: MGD loss 가중치 (default: 7e-3, 공식 코드 참고)
        temperature: KL loss temperature (default: 4.0)
        alpha_ce: CE loss 가중치 (default: 0.1)
    """

    def __init__(self, teacher, student, teacher_channels, student_channels,
                 mask_ratio=0.5, lambda_mgd=7e-3, temperature=4.0, alpha_ce=0.1):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.mask_ratio = mask_ratio
        self.lambda_mgd = lambda_mgd
        self.temperature = temperature
        self.alpha_ce = alpha_ce

        # Freeze teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Channel alignment: student -> teacher channel dimension
        self.align = nn.Conv2d(student_channels, teacher_channels, 1, bias=False)

        # Generation module (공식 코드 참고)
        self.generation = nn.Sequential(
            nn.Conv2d(teacher_channels, teacher_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(teacher_channels, teacher_channels, 3, padding=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.align, *self.generation]:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _generate_mask(self, feat):
        """
        Spatial random mask 생성 (공식 코드 방식).
        
        Args:
            feat: feature map [B, C, H, W]
            
        Returns:
            mask: binary mask [B, 1, H, W] (1=keep, 0=mask)
        """
        B, C, H, W = feat.shape
        # 채널 차원은 동일하게, spatial만 마스킹
        mask = torch.ones(B, 1, H, W, device=feat.device)
        # 랜덤 마스킹
        rand = torch.rand(B, 1, H, W, device=feat.device)
        mask[rand < self.mask_ratio] = 0
        return mask

    def forward(self, x, labels):
        """
        Returns:
            dict with losses and logits
        """
        # Student forward with features
        logits_s, feats_s = self.student(x, return_features=True)

        # Teacher forward with features  
        with torch.no_grad():
            logits_t, feats_t = self.teacher(x, return_features=True)

        # Task loss (CE + KL)
        loss_ce = F.cross_entropy(logits_s, labels)
        T = self.temperature
        loss_kl = F.kl_div(
            F.log_softmax(logits_s / T, dim=1),
            F.softmax(logits_t / T, dim=1),
            reduction='batchmean'
        ) * (T * T)
        loss_task = self.alpha_ce * loss_ce + (1 - self.alpha_ce) * loss_kl

        # MGD loss
        # Student 최종 feature를 teacher 채널에 맞춤
        f_s = feats_s['stage3']  # CIFAR ResNet의 마지막 stage
        f_t = feats_t['stage3']

        f_s_aligned = self.align(f_s)  # [B, C_t, H, W]

        # 마스킹
        mask = self._generate_mask(f_s_aligned)
        f_s_masked = f_s_aligned * mask

        # Generation module로 teacher feature 복원
        f_s_generated = self.generation(f_s_masked)

        # MSE loss
        loss_mgd = F.mse_loss(f_s_generated, f_t)

        # Total loss
        loss = loss_task + self.lambda_mgd * loss_mgd

        return {
            'loss': loss,
            'loss_ce': loss_ce.item(),
            'loss_kl': loss_kl.item(),
            'loss_task': loss_task.item(),
            'loss_mgd': loss_mgd.item(),
            'logits_student': logits_s,
        }

    def get_learnable_parameters(self):
        """학습 대상: student + align + generation module"""
        params = list(self.student.parameters())
        params += list(self.align.parameters())
        params += list(self.generation.parameters())
        return params

    def get_extra_parameters(self):
        """추가 파라미터 수 (align + generation)"""
        n_align = sum(p.numel() for p in self.align.parameters())
        n_gen = sum(p.numel() for p in self.generation.parameters())
        return {'align': n_align, 'generation': n_gen, 'total': n_align + n_gen}
