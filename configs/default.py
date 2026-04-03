"""
기본 하이퍼파라미터 설정.
실험 노트북에서 override 가능.
"""

# ── 학습 설정 ──
EPOCHS = 240
BATCH_SIZE = 128
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
LR_SCHEDULE = 'multistep'
MILESTONES = [150, 180, 210]

# ── Vanilla KD ──
KD_TEMPERATURE = 4.0
KD_ALPHA = 0.1          # CE weight (KL weight = 1-alpha)

# ── MGD ──
MGD_MASK_RATIO = 0.5
MGD_LAMBDA = 7e-3        # 공식 코드 기본값

# ── IMFD ──
IMFD_MASK_STAGE = 2      # 마스킹 위치 (sweet spot)
IMFD_MASK_RATIO = 0.5    # 마스킹 비율
IMFD_BETA = 1.0          # L_feat 가중치
IMFD_FEAT_LOSS = 'mse'   # 'mse' | 'cosine' | 'norm_mse'
IMFD_MASK_TYPE = 'hard'  # 'hard' | 'soft'
IMFD_SOFT_GAMMA = 0.5    # soft mask 감쇠

# ── CIFAR-100 Teacher-Student 조합 ──
CIFAR100_PAIRS = {
    'R56_R20': {'teacher': 'resnet56', 'student': 'resnet20'},
    'R110_R20': {'teacher': 'resnet110', 'student': 'resnet20'},
    'R110_R32': {'teacher': 'resnet110', 'student': 'resnet32'},
}

# ── Ablation 실험 범위 ──
ABLATION_MASK_STAGES = [1, 2, 3]
ABLATION_MASK_RATIOS = [0.1, 0.2, 0.3, 0.5, 0.7]
ABLATION_BETAS = [0.5, 1.0, 2.0, 5.0, 10.0]
ABLATION_FEAT_LOSSES = ['mse', 'cosine', 'norm_mse']
ABLATION_MASK_TYPES = [('hard', None), ('soft', 0.3), ('soft', 0.5), ('soft', 0.7)]
