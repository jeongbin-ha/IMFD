"""
Vanilla Knowledge Distillation (Hinton et al., 2015)
L = α * L_CE(student, labels) + (1-α) * T² * L_KL(student_soft, teacher_soft)

Baseline distiller.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VanillaKD(nn.Module):
    """
    Vanilla KD: logit-based knowledge distillation.
    
    Args:
        teacher: pretrained teacher model (frozen)
        student: student model to train
        temperature: softmax temperature (default: 4.0)
        alpha: CE loss weight (default: 0.1, KL weight = 1-alpha)
    """

    def __init__(self, teacher, student, temperature=4.0, alpha=0.1):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.temperature = temperature
        self.alpha = alpha

        # Freeze teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def forward(self, x, labels):
        """
        Args:
            x: input images [B, C, H, W]
            labels: ground truth labels [B]
            
        Returns:
            dict with 'loss' (total), 'loss_ce', 'loss_kl', 'logits_student'
        """
        # Student forward
        logits_s = self.student(x)

        # Teacher forward (no grad)
        with torch.no_grad():
            logits_t = self.teacher(x)

        # CE loss with ground truth
        loss_ce = F.cross_entropy(logits_s, labels)

        # KL divergence loss with soft targets
        T = self.temperature
        loss_kl = F.kl_div(
            F.log_softmax(logits_s / T, dim=1),
            F.softmax(logits_t / T, dim=1),
            reduction='batchmean'
        ) * (T * T)

        # Total loss
        loss = self.alpha * loss_ce + (1 - self.alpha) * loss_kl

        return {
            'loss': loss,
            'loss_ce': loss_ce.item(),
            'loss_kl': loss_kl.item(),
            'logits_student': logits_s,
        }

    def get_learnable_parameters(self):
        """학습 대상 파라미터 반환 (student만)"""
        return list(self.student.parameters())
