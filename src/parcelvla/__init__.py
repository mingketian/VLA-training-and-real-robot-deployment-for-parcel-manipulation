"""ParcelVLA - GR00T N1.7 vision-language-action policies on a dual-arm SIASUN cobot.

An end-to-end path from teleoperated demonstrations to a policy running on a real
robot: dataset conversion, open-loop evaluation, deployment-readiness benchmarking,
closed-loop control with safety guards, and DAgger-style correction collection.

Quick start::

    from parcelvla.embodiment import SIASUN_DUAL_ARM
    from parcelvla.deploy import DeploymentLoop, SimulatedRobotInterface

    print(SIASUN_DUAL_ARM.describe())
"""

from __future__ import annotations

__version__ = "0.1.0"

from parcelvla.control.arm import ArmCommandConverter, GuardKind
from parcelvla.control.hand import HandCommandConverter, converter_for
from parcelvla.deploy.node import DeploymentLoop, SimulatedRobotInterface, StopReason
from parcelvla.embodiment.modality import SIASUN_MODALITY, ModalityConfig
from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, ActionSpace, EmbodimentSpec, Side
from parcelvla.eval.openloop import Episode, EvaluationReport, OpenLoopEvaluator
from parcelvla.policy.client import ActionChunkBuffer, GR00TPolicyClient

__all__ = [
    "ActionChunkBuffer", "ActionSpace", "ArmCommandConverter", "DeploymentLoop",
    "EmbodimentSpec", "Episode", "EvaluationReport", "GR00TPolicyClient", "GuardKind",
    "HandCommandConverter", "ModalityConfig", "OpenLoopEvaluator", "SIASUN_DUAL_ARM",
    "SIASUN_MODALITY", "Side", "SimulatedRobotInterface", "StopReason",
    "__version__", "converter_for",
]
