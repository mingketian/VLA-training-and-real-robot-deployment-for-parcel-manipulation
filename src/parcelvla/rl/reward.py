"""What "better" means, written down before anything optimises against it.

A VLA fine-tuned by behaviour cloning is optimising the wrong objective. It is trained
to match the demonstrator's actions, and it is deployed to pick up parcels. Those two
agree until the policy leaves the demonstration distribution, at which point matching
the demonstrator is undefined and picking up the parcel is still perfectly well defined.
Reinforcement learning is how you optimise the second one directly.

Writing the reward down is most of the work, and getting it wrong is how RL on a real
robot produces a policy that is worse than the one it started from in ways nobody
predicted. Three rules held here:

**Terminal reward dominates.** The task is binary — the parcel is lifted or it is not.
Shaping exists to make the gradient findable, not to become the objective. Every shaping
term is bounded so that no accumulation of shaping can outweigh a single failed grasp.

**Shaping only rewards things that are true.** Distance-to-parcel shaping rewards
approach, which is genuinely progress. Rewarding *downward* motion, or velocity, or
smoothness-for-its-own-sake, rewards proxies that a policy will learn to satisfy without
doing the task. The classic failure here is a policy that hovers at the perfect
pre-grasp pose forever because approaching is rewarded and grasping risks a penalty.
:attr:`RewardSpec.time_penalty` exists precisely to make hovering cost something.

**Safety is a penalty, not a constraint to be discovered.** Guard firings and workcell
violations carry a large negative reward, but they are also physically prevented by
:mod:`parcelvla.control.arm`. The penalty is there so the policy learns not to *want*
them; the guards are there because learning takes time and the arm is real.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "Outcome",
    "RewardSpec",
    "RewardBreakdown",
    "StepContext",
    "compute_step_reward",
    "compute_terminal_reward",
    "PARCEL_REWARD",
]


class Outcome(str, Enum):
    """How an episode ended."""

    LIFTED = "lifted"
    """The parcel left the table in the hand. The only success."""

    MISSED = "missed"
    """The hand closed on nothing."""

    DROPPED = "dropped"
    """Grasped, then lost during the lift."""

    TIMEOUT = "timeout"
    """The phase budget ran out with the parcel still on the table."""

    GUARD_ABORT = "guard_abort"
    """A guard storm or a workcell violation ended the rollout."""

    OPERATOR_ABORT = "operator_abort"
    """A human stopped it. Not the policy's fault, and not scored as failure."""


@dataclass(frozen=True)
class RewardSpec:
    """The reward function's constants, all in one auditable place."""

    # ── terminal ──────────────────────────────────────────────────────
    success: float = 10.0
    missed_grasp: float = -1.0
    """Deliberately *milder* than a timeout. See :attr:`timeout`."""

    dropped: float = -3.0
    """Worse than a miss. A miss wastes a cycle; a drop puts a parcel on the floor
    outside the crate, which needs a human."""

    timeout: float = -2.0
    """Worse than missing. The ordering is the point, not the magnitude: if running out
    the clock were cheaper than a failed attempt, a policy with a low success rate would
    correctly learn to stall at a safe pre-grasp pose forever. Attempting and failing
    has to beat not attempting, or the whole cell stops."""

    guard_abort: float = -5.0

    # ── shaping ───────────────────────────────────────────────────────
    approach_scale: float = 1.0
    """Reward for closing the distance to the parcel, per metre."""

    approach_cap: float = 2.0
    """Total shaping reward available from approach across an entire episode. Bounded
    so no amount of hovering-and-approaching can outweigh a failed grasp."""

    lift_scale: float = 4.0
    """Reward per metre of lift, once the parcel is held."""

    time_penalty: float = 0.01
    """Per control step. Small, and the reason a hovering policy is not optimal."""

    guard_penalty: float = 0.25
    """Per guard firing. The arm is physically stopped anyway; this teaches the policy
    not to try."""

    jerk_penalty: float = 0.02
    """Per unit of action second-difference. Smoothness matters on real hardware -
    a jittery trajectory is tracked faithfully by the servo and wears the arm - but it
    is weighted an order of magnitude below the task terms so it cannot become the
    objective."""

    residual_penalty: float = 0.05
    """Per unit of residual magnitude. Keeps the learned correction small: the base
    policy is a good prior, and a large residual means the RL layer has quietly
    replaced it rather than improved it."""

    def __post_init__(self) -> None:
        if self.success <= 0:
            raise ValueError("success reward must be positive")
        if self.approach_cap < 0:
            raise ValueError("approach_cap must be non-negative")
        worst_failure = min(
            self.missed_grasp, self.dropped, self.timeout, self.guard_abort
        )
        if self.approach_cap > abs(worst_failure):
            raise ValueError(
                f"approach_cap={self.approach_cap} exceeds the worst failure penalty "
                f"({worst_failure}); shaping could then outweigh failing the task, "
                "which is exactly the reward hack this bound exists to prevent"
            )


PARCEL_REWARD = RewardSpec()
"""The deployed reward."""


@dataclass
class StepContext:
    """Everything one step's reward depends on."""

    distance_to_parcel_m: float
    previous_distance_m: float
    height_above_grasp_m: float = 0.0
    holding: bool = False
    guard_events: int = 0
    residual_magnitude: float = 0.0
    jerk: float = 0.0
    approach_credit_used: float = 0.0
    """How much of the approach shaping budget this episode has already spent."""


@dataclass
class RewardBreakdown:
    """The reward, and where every part of it came from.

    Itemised on purpose. A scalar reward that went down tells you nothing; a breakdown
    showing the approach term went up while the guard term collapsed tells you the
    policy found the workcell boundary.
    """

    terms: dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return sum(self.terms.values())

    def add(self, name: str, value: float) -> None:
        if value:
            self.terms[name] = self.terms.get(name, 0.0) + value

    def merge(self, other: RewardBreakdown) -> RewardBreakdown:
        merged = RewardBreakdown(dict(self.terms))
        for name, value in other.terms.items():
            merged.add(name, value)
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 6),
            "terms": {name: round(value, 6) for name, value in self.terms.items()},
        }

    def __str__(self) -> str:
        if not self.terms:
            return "reward 0.000000 (no terms)"
        parts = ", ".join(
            f"{name} {value:+.4f}"
            for name, value in sorted(self.terms.items(), key=lambda kv: -abs(kv[1]))
        )
        return f"reward {self.total:+.6f}  [{parts}]"


def compute_step_reward(
    context: StepContext, spec: RewardSpec = PARCEL_REWARD
) -> tuple[RewardBreakdown, float]:
    """Reward for one control step. Returns the breakdown and the approach credit spent.

    The caller carries ``approach_credit_used`` forward across the episode; the shaping
    budget is per-episode, not per-step, and a policy that oscillates toward and away
    from the parcel must not be able to collect the approach bonus repeatedly.
    """
    breakdown = RewardBreakdown()
    credit_spent = 0.0

    if not context.holding:
        progress = context.previous_distance_m - context.distance_to_parcel_m
        if progress > 0:
            remaining = max(spec.approach_cap - context.approach_credit_used, 0.0)
            reward = min(progress * spec.approach_scale, remaining)
            credit_spent = reward
            breakdown.add("approach", reward)
        elif progress < 0:
            # Moving away is not penalised symmetrically: retreating to re-approach is a
            # legitimate recovery, and penalising it teaches the policy to commit to a
            # bad approach rather than back out of one.
            breakdown.add("retreat", progress * spec.approach_scale * 0.25)
    else:
        breakdown.add("lift", max(context.height_above_grasp_m, 0.0) * spec.lift_scale)

    breakdown.add("time", -spec.time_penalty)
    breakdown.add("guards", -spec.guard_penalty * context.guard_events)
    breakdown.add("jerk", -spec.jerk_penalty * abs(context.jerk))
    breakdown.add("residual", -spec.residual_penalty * abs(context.residual_magnitude))
    return breakdown, credit_spent


def compute_terminal_reward(
    outcome: Outcome, spec: RewardSpec = PARCEL_REWARD
) -> RewardBreakdown:
    """Reward for how the episode ended. This is the term that should dominate."""
    breakdown = RewardBreakdown()
    value = {
        Outcome.LIFTED: spec.success,
        Outcome.MISSED: spec.missed_grasp,
        Outcome.DROPPED: spec.dropped,
        Outcome.TIMEOUT: spec.timeout,
        Outcome.GUARD_ABORT: spec.guard_abort,
        Outcome.OPERATOR_ABORT: 0.0,
    }[outcome]
    breakdown.add(f"terminal:{outcome.value}", value)
    return breakdown


def episode_return(
    contexts: Sequence[StepContext],
    outcome: Outcome,
    spec: RewardSpec = PARCEL_REWARD,
) -> RewardBreakdown:
    """Total undiscounted return for one episode, itemised.

    Threads the approach credit through so the per-episode shaping budget is respected
    even when the caller hands over raw contexts.
    """
    total = RewardBreakdown()
    credit = 0.0
    for context in contexts:
        context.approach_credit_used = credit
        breakdown, spent = compute_step_reward(context, spec)
        credit += spent
        total = total.merge(breakdown)
    return total.merge(compute_terminal_reward(outcome, spec))


def discounted_return(rewards: Sequence[float], gamma: float = 0.99) -> float:
    """Standard discounted return, for value targets."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma={gamma} must lie in (0, 1]")
    total = 0.0
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def sanity_check(spec: RewardSpec = PARCEL_REWARD, *, horizon: int = 130) -> list[str]:
    """Look for the reward hacks this spec is supposed to rule out.

    Run before training, not after. Every item here is a policy that scores well without
    doing the task, and each one has been found in the wild by somebody.
    """
    problems: list[str] = []

    # A stalling policy approaches, collects the full shaping budget, and times out.
    # A trying policy does the same and then misses. Both pay the same time and
    # approach terms, so the comparison reduces to the two terminal rewards.
    if spec.timeout > spec.missed_grasp:
        problems.append(
            f"timeout ({spec.timeout:+.2f}) is milder than a missed grasp "
            f"({spec.missed_grasp:+.2f}), so stalling at a safe pose scores better than "
            "attempting the grasp. A policy with a low success rate will learn to stall."
        )

    break_even = (spec.timeout - spec.missed_grasp) / (spec.success - spec.missed_grasp)
    if break_even > 0.25:
        problems.append(
            f"attempting only pays above a {break_even:.0%} success rate, which is "
            "above the measured baseline; the policy will rationally stop trying"
        )

    if spec.success <= abs(spec.dropped) + spec.approach_cap:
        problems.append(
            "success does not clearly dominate a drop plus full approach shaping; the "
            "policy can farm shaping and treat the task as optional"
        )

    max_lift_shaping = spec.lift_scale * 0.5
    if max_lift_shaping > spec.success:
        problems.append(
            f"lift shaping can reach {max_lift_shaping:+.2f}, above the success reward "
            f"of {spec.success:+.2f}: raising the arm becomes worth more than the task"
        )

    if spec.guard_penalty * horizon < abs(spec.guard_abort):
        problems.append(
            "a full episode of guard firings costs less than one guard abort, so "
            "grinding along the workcell boundary is cheaper than triggering the abort"
        )

    return problems


def describe(spec: RewardSpec = PARCEL_REWARD) -> str:
    lines = [
        "reward:",
        f"  success            {spec.success:+7.2f}",
        f"  missed grasp       {spec.missed_grasp:+7.2f}",
        f"  dropped            {spec.dropped:+7.2f}",
        f"  timeout            {spec.timeout:+7.2f}",
        f"  guard abort        {spec.guard_abort:+7.2f}",
        f"  approach           {spec.approach_scale:+7.2f} /m, "
        f"capped at {spec.approach_cap:+.2f} per episode",
        f"  lift               {spec.lift_scale:+7.2f} /m while holding",
        f"  time              {-spec.time_penalty:+8.3f} /step",
        f"  guard fired       {-spec.guard_penalty:+8.3f} each",
        f"  jerk              {-spec.jerk_penalty:+8.3f} /unit",
        f"  residual          {-spec.residual_penalty:+8.3f} /unit",
    ]
    problems = sanity_check(spec)
    if problems:
        lines.append("  sanity check:")
        lines.extend(f"    ! {problem}" for problem in problems)
    else:
        lines.append("  sanity check: no known reward hack is profitable")
    return "\n".join(lines)


def distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Euclidean distance between two positions, in metres."""
    return math.sqrt(
        sum((a - b) ** 2 for a, b in zip(first[:3], second[:3], strict=False))
    )
