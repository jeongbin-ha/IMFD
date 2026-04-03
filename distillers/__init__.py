"""
Distiller factory.
"""

from .vanilla_kd import VanillaKD
from .mgd import MGD
from .imfd import IMFD


def get_distiller(name, teacher, student, dataset='cifar100', **kwargs):
    """
    Distiller 팩토리.
    
    Args:
        name: 'vanilla_kd', 'mgd', 'imfd'
        teacher: teacher model
        student: student model
        dataset: 데이터셋 이름
        **kwargs: distiller별 추가 인자
        
    Returns:
        distiller 인스턴스
    """
    # 채널 수 자동 감지
    t_channels = teacher.get_stage_channels()['stage3']
    s_channels = student.get_stage_channels()['stage3']

    if name == 'vanilla_kd':
        return VanillaKD(teacher, student, **kwargs)

    elif name == 'mgd':
        return MGD(teacher, student,
                   teacher_channels=t_channels,
                   student_channels=s_channels,
                   **kwargs)

    elif name == 'imfd':
        return IMFD(teacher, student,
                    teacher_channels=t_channels,
                    student_channels=s_channels,
                    **kwargs)

    else:
        raise ValueError(f"Unknown distiller: {name}. Available: vanilla_kd, mgd, imfd")
