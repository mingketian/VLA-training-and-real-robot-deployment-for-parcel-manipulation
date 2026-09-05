"""The SIASUN dual-arm embodiment and its GR00T modality configuration."""

from parcelvla.embodiment.modality import (
    SIASUN_MODALITY,
    ModalityConfig,
    ModalitySlice,
    frame_variant,
    horizon_variant,
)
from parcelvla.embodiment.spec import (
    ARM_JOINT_LIMITS,
    CAMERAS,
    SIASUN_DUAL_ARM,
    ActionSpace,
    CameraSpec,
    CartesianLimits,
    EmbodimentSpec,
    HandSpec,
    JointLimits,
    Side,
)

__all__ = [
    "ARM_JOINT_LIMITS", "CAMERAS", "SIASUN_DUAL_ARM", "SIASUN_MODALITY",
    "ActionSpace", "CameraSpec", "CartesianLimits", "EmbodimentSpec", "HandSpec",
    "JointLimits", "ModalityConfig", "ModalitySlice", "Side",
    "frame_variant", "horizon_variant",
]
