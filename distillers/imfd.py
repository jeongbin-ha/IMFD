"""
Implicit Masked Feature Distillation (IMFD) — 제안 방법론

핵심 아이디어:
- Student의 중간 stage에서 feature를 마스킹
- 마스킹된 feature가 student 후반 layer를 통과
- 최종 feature가 teacher의 최종 feature를 모방하도록 학습
- 별도 generation module 없이 student backbone 자체가 복원기 역할

L = L_task + beta * L_feat

Ablation을 위해 다음 변수들을 모두 설정 가능:
- mask_stage: 마스킹 위치 (1, 2, 3)
- mask_ratio: 마스킹 비율 (0.0 ~ 1.0)
- beta: L_feat 가중치
- feat_loss_type: feature loss 종류 ('mse', 'cosine', 'norm_mse')
- mask_type: 마스킹 방식 ('hard', 'soft')
- soft_gamma: soft masking 시 감쇠 계수
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IMFD(nn.Module):
    """
    Implicit Masked Feature Distillation.
    
    Args:
        teacher: pretrained teacher model (frozen)
        student: student model to train
        teacher_channels: teacher 최종 feature 채널 수
        student_channels: student 최종 feature 채널 수
        mask_stage: 마스킹할 stage 번호 (1, 2, 3) — default: 2
        mask_ratio: 마스킹 비율 — default: 0.5
        beta: L_feat 가중치 — default: 1.0
        feat_loss_type: 'mse' | 'cosine' | 'norm_mse' — default: 'mse'
        mask_type: 'hard' | 'soft' — default: 'hard'
        soft_gamma: soft mask 감쇠 계수 (mask_type='soft'일 때 사용) — default: 0.5
        temperature: KL loss temperature — default: 4.0
        alpha_ce: CE loss 가중치 — default: 0.1
    """

    def __init__(self, teacher, student, teacher_channels, student_channels,
                 mask_stage=2, mask_ratio=0.5, beta=1.0,
                 feat_loss_type='mse', mask_type='hard', soft_gamma=0.5,
                 temperature=4.0, alpha_ce=0.1):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.mask_stage = mask_stage
        self.mask_ratio = mask_ratio
        self.beta = beta
        self.feat_loss_type = feat_loss_type
        self.mask_type = mask_type
        self.soft_gamma = soft_gamma
        self.temperature = temperature
        self.alpha_ce = alpha_ce

        # Freeze teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Channel alignment: student 최종 feature -> teacher 최종 feature
        # student_channels: student의 stage3 출력 채널
        # teacher_channels: teacher의 stage3 출력 채널
        if student_channels != teacher_channels:
            self.align = nn.Conv2d(student_channels, teacher_channels, 1, bias=False)
            nn.init.kaiming_normal_(self.align.weight, mode='fan_out', nonlinearity='relu')
        else:
            self.align = nn.Identity()

    def _generate_mask(self, feat):
        """
        Spatial random mask 생성.
        
        Args:
            feat: feature map [B, C, H, W]
            
        Returns:
            mask: [B, 1, H, W]
                hard: binary (0 or 1)
                soft: continuous (1-gamma or 1)
        """
        B, C, H, W = feat.shape
        rand = torch.rand(B, 1, H, W, device=feat.device)

        if self.mask_type == 'hard':
            # Hard mask: 0 or 1
            mask = (rand >= self.mask_ratio).float()
        elif self.mask_type == 'soft':
            # Soft mask: (1-gamma) or 1
            mask = torch.ones(B, 1, H, W, device=feat.device)
            mask[rand < self.mask_ratio] = 1.0 - self.soft_gamma
        else:
            raise ValueError(f"Unknown mask_type: {self.mask_type}")

        return mask

    def _compute_feat_loss(self, f_s, f_t):
        """
        Feature matching loss 계산.
        
        Args:
            f_s: student의 masked path 최종 feature (aligned) [B, C, H, W]
            f_t: teacher의 최종 feature [B, C, H, W]
            
        Returns:
            loss scalar
        """
        if self.feat_loss_type == 'mse':
            return F.mse_loss(f_s, f_t)

        elif self.feat_loss_type == 'cosine':
            # Channel-wise cosine similarity의 평균
            # [B, C, H, W] -> [B, H*W, C]로 reshape 후 cosine
            B, C, H, W = f_s.shape
            f_s_flat = f_s.permute(0, 2, 3, 1).reshape(-1, C)
            f_t_flat = f_t.permute(0, 2, 3, 1).reshape(-1, C)
            cos_sim = F.cosine_similarity(f_s_flat, f_t_flat, dim=1)
            return (1 - cos_sim).mean()

        elif self.feat_loss_type == 'norm_mse':
            # Channel-wise normalized MSE (PKD-style)
            f_s_norm = F.normalize(f_s, p=2, dim=1)
            f_t_norm = F.normalize(f_t, p=2, dim=1)
            return F.mse_loss(f_s_norm, f_t_norm)

        else:
            raise ValueError(f"Unknown feat_loss_type: {self.feat_loss_type}")

    def forward(self, x, labels):
        """
        Dual-path forward.
        
        Normal path: 전체 backbone → classifier → L_task
        Masked path: S1→Sk → mask → Sk+1→S3 → align → L_feat(F_T)
        
        Returns:
            dict with all losses and logits
        """
        # ── Teacher forward ──
        with torch.no_grad():
            logits_t, feats_t = self.teacher(x, return_features=True)
            f_t = feats_t['stage3']  # teacher 최종 feature

        # ── Student Normal path ──
        logits_s, feats_s = self.student(x, return_features=True)

        # Task loss (CE + KL)
        loss_ce = F.cross_entropy(logits_s, labels)
        T = self.temperature
        loss_kl = F.kl_div(
            F.log_softmax(logits_s / T, dim=1),
            F.softmax(logits_t / T, dim=1),
            reduction='batchmean'
        ) * (T * T)
        loss_task = self.alpha_ce * loss_ce + (1 - self.alpha_ce) * loss_kl

        # ── Student Masked path ──
        # 마스킹 위치의 feature 가져오기
        stage_key = f'stage{self.mask_stage}'
        f_intermediate = feats_s[stage_key]  # 이미 normal path에서 계산됨

        # 마스킹 적용
        mask = self._generate_mask(f_intermediate)
        f_masked = f_intermediate * mask

        # 후반 layer 통과 (student backbone 자체가 복원기)
        f_restored = self.student.forward_from_stage(f_masked, self.mask_stage)

        # Alignment + Feature loss
        f_restored_aligned = self.align(f_restored)

        # Teacher feature의 spatial size에 맞춤 (보통 동일하지만 안전장치)
        if f_restored_aligned.shape[2:] != f_t.shape[2:]:
            f_restored_aligned = F.adaptive_avg_pool2d(f_restored_aligned, f_t.shape[2:])

        loss_feat = self._compute_feat_loss(f_restored_aligned, f_t)

        # ── Total loss ──
        loss = loss_task + self.beta * loss_feat

        return {
            'loss': loss,
            'loss_ce': loss_ce.item(),
            'loss_kl': loss_kl.item(),
            'loss_task': loss_task.item(),
            'loss_feat': loss_feat.item(),
            'logits_student': logits_s,
            # 디버깅/시각화용
            'mask_ratio_actual': (1 - mask.mean()).item(),
        }

    def get_learnable_parameters(self):
        """학습 대상: student + alignment layer"""
        params = list(self.student.parameters())
        if not isinstance(self.align, nn.Identity):
            params += list(self.align.parameters())
        return params

    def get_extra_parameters(self):
        """추가 파라미터 수 (alignment layer만)"""
        if isinstance(self.align, nn.Identity):
            return {'align': 0, 'total': 0}
        n_align = sum(p.numel() for p in self.align.parameters())
        return {'align': n_align, 'total': n_align}

    def get_config(self):
        """현재 설정 반환 (실험 기록용)"""
        return {
            'mask_stage': self.mask_stage,
            'mask_ratio': self.mask_ratio,
            'beta': self.beta,
            'feat_loss_type': self.feat_loss_type,
            'mask_type': self.mask_type,
            'soft_gamma': self.soft_gamma if self.mask_type == 'soft' else None,
            'temperature': self.temperature,
            'alpha_ce': self.alpha_ce,
        }
