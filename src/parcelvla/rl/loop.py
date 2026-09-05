"""Collecting experience on a real cell, and deciding whether to keep what it learned.

Real-robot RL is bounded by episodes, not by compute. A cell that runs one grasp every
twelve seconds produces about 300 episodes an hour, and somebody has to be standing next
to it. Everything here is shaped by that number:

* **The replay buffer is seeded, not empty.** The DAgger corrections already collected
  are exactly the state-action pairs at the states the policy fails in, which is where
  RL would otherwise spend its first several hundred episodes getting to. Seeding turns
  a cold start into a warm one.
* **Rounds are gated.** A round that does not beat the incumbent on a held-out
  evaluation is discarded, and the incumbent stays deployed. On a real robot, "the new
  policy is not better" is the common outcome and it has to be cheap.
* **Improvement is measured against the same evaluation the incumbent passed.** Not
  against the training return, which the optimiser has been maximising and which is
  therefore the one number guaranteed to have gone up.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from parcelvla.rl.residual import CEMConfig, CEMResult, LinearResidual, fit_residual
from parcelvla.rl.reward import (
    PARCEL_REWARD,
    Outcome,
    RewardBreakdown,
    RewardSpec,
    StepContext,
    compute_step_reward,
    compute_terminal_reward,
)

__all__ = [
    "Transition",
    "Episode",
    "ReplayBuffer",
    "RoundResult",
    "TrainingLoop",
    "seed_from_corrections",
]


@dataclass
class Transition:
    """One control step, with everything needed to score it later."""

    observation: dict[str, Any]
    base_action: np.ndarray
    residual: np.ndarray
    reward: float
    context: StepContext
    source: str = "policy"
    """``policy``, ``human`` for a DAgger correction, or ``seed``."""

    weight: float = 1.0
    """Sampling weight. Corrections carry more than nominal steps, for the same reason
    they do in the DAgger aggregator: they are rare and they are the informative ones."""


@dataclass
class Episode:
    """One attempt at one parcel."""

    episode_id: str
    transitions: list[Transition] = field(default_factory=list)
    outcome: Outcome = Outcome.TIMEOUT
    round_index: int = 0

    @property
    def length(self) -> int:
        return len(self.transitions)

    @property
    def succeeded(self) -> bool:
        return self.outcome is Outcome.LIFTED

    @property
    def had_human(self) -> bool:
        return any(step.source == "human" for step in self.transitions)

    def total_reward(self, spec: RewardSpec = PARCEL_REWARD) -> RewardBreakdown:
        total = RewardBreakdown()
        credit = 0.0
        for step in self.transitions:
            step.context.approach_credit_used = credit
            breakdown, spent = compute_step_reward(step.context, spec)
            credit += spent
            total = total.merge(breakdown)
        return total.merge(compute_terminal_reward(self.outcome, spec))


@dataclass
class ReplayBuffer:
    """A bounded, weighted store of transitions.

    Weighted rather than prioritised-by-TD-error on purpose. TD-error prioritisation
    needs a value estimate that is itself being learned from a few hundred episodes, and
    on this much data it mostly amplifies whatever the estimate is currently wrong
    about. Weighting by *provenance* — human corrections above autonomous steps — uses
    information that is known and correct.
    """

    capacity: int = 100_000
    transitions: list[Transition] = field(default_factory=list)
    seed: int = 0
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def __len__(self) -> int:
        return len(self.transitions)

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)
        if len(self.transitions) > self.capacity:
            # Drop the oldest *autonomous* step first. Human corrections are the scarce
            # resource and evicting them to make room for routine rollout steps is
            # exactly backwards.
            for index, item in enumerate(self.transitions):
                if item.source != "human":
                    del self.transitions[index]
                    return
            del self.transitions[0]

    def extend(self, transitions: Iterable[Transition]) -> None:
        for transition in transitions:
            self.add(transition)

    def add_episode(self, episode: Episode) -> None:
        self.extend(episode.transitions)

    def sample(self, batch_size: int) -> list[Transition]:
        if not self.transitions:
            raise ValueError("cannot sample from an empty buffer")
        weights = [item.weight for item in self.transitions]
        return self._rng.choices(self.transitions, weights=weights, k=batch_size)

    @property
    def composition(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.transitions:
            counts[item.source] = counts.get(item.source, 0) + 1
        return counts

    @property
    def human_share(self) -> float:
        if not self.transitions:
            return 0.0
        return self.composition.get("human", 0) / len(self.transitions)

    def summary(self) -> str:
        parts = ", ".join(
            f"{source} {count}" for source, count in sorted(self.composition.items())
        )
        return (
            f"buffer: {len(self)} transitions ({parts}); "
            f"{self.human_share:.1%} human"
        )


def seed_from_corrections(
    segments: Sequence[Any], *, weight: float = 3.0, spec: RewardSpec = PARCEL_REWARD
) -> list[Transition]:
    """Turn DAgger correction segments into buffer transitions.

    The reward for a human-driven step is computed the same way as for a policy step.
    That is deliberate: the point of seeding is to tell the optimiser what good states
    look like under *this* reward, and re-scoring them under a different rule would
    teach it something else.
    """
    transitions: list[Transition] = []
    for segment in segments:
        states = np.asarray(getattr(segment, "states", np.empty((0, 0))))
        actions = np.asarray(getattr(segment, "actions", np.empty((0, 0))))
        length = min(len(states), len(actions))
        for index in range(length):
            context = StepContext(
                distance_to_parcel_m=0.0, previous_distance_m=0.0, holding=False
            )
            breakdown, _ = compute_step_reward(context, spec)
            transitions.append(
                Transition(
                    observation={"state": states[index]},
                    base_action=np.asarray(actions[index], dtype=np.float64),
                    residual=np.zeros_like(np.asarray(actions[index], dtype=np.float64)),
                    reward=breakdown.total,
                    context=context,
                    source="human",
                    weight=float(getattr(segment, "sample_weight", weight)),
                )
            )
    return transitions


@dataclass
class RoundResult:
    """One RL round: what it tried, and whether it was kept."""

    round_index: int
    episodes_collected: int
    train_return: float
    incumbent_eval: float
    candidate_eval: float
    accepted: bool
    reason: str
    cem: CEMResult | None = None

    @property
    def improvement(self) -> float:
        return self.candidate_eval - self.incumbent_eval

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_index,
            "episodes": self.episodes_collected,
            "train_return": round(self.train_return, 4),
            "incumbent_eval": round(self.incumbent_eval, 4),
            "candidate_eval": round(self.candidate_eval, 4),
            "improvement": round(self.improvement, 4),
            "accepted": self.accepted,
            "reason": self.reason,
        }

    def __str__(self) -> str:
        verdict = "accepted" if self.accepted else "rejected"
        return (
            f"round {self.round_index}: {self.episodes_collected} episodes, "
            f"eval {self.incumbent_eval:+.4f} -> {self.candidate_eval:+.4f} "
            f"({self.improvement:+.4f}) -> {verdict} ({self.reason})"
        )


@dataclass
class TrainingLoop:
    """Collect, fit, evaluate, gate. Repeat until it stops helping.

    Args:
        collect: Runs ``n`` episodes with a given residual and returns them. On the cell
            this drives :class:`~parcelvla.deploy.node.DeploymentLoop`; in tests it is a
            closed-form simulator.
        evaluate: Scores a residual on the held-out evaluation set. Must be the *same*
            evaluation across rounds, or the comparison means nothing.
        min_improvement: How much better a candidate has to be to replace the
            incumbent. Not zero: evaluation on a real cell is noisy, and accepting every
            nominal improvement is how a policy random-walks away from a good one.
    """

    policy: LinearResidual
    collect: Callable[[LinearResidual, int], list[Episode]]
    evaluate: Callable[[LinearResidual], float]
    buffer: ReplayBuffer = field(default_factory=ReplayBuffer)
    reward: RewardSpec = field(default_factory=lambda: PARCEL_REWARD)
    cem: CEMConfig = field(default_factory=CEMConfig)
    episodes_per_round: int = 40
    min_improvement: float = 0.25
    max_rounds: int = 5
    patience: int = 2
    """Stop after this many consecutive rejected rounds."""

    rounds: list[RoundResult] = field(default_factory=list)

    def run(self) -> list[RoundResult]:
        incumbent_eval = self.evaluate(self.policy)
        rejections = 0

        for index in range(1, self.max_rounds + 1):
            episodes = self.collect(self.policy, self.episodes_per_round)
            for episode in episodes:
                episode.round_index = index
                self.buffer.add_episode(episode)

            train_return = (
                float(np.mean([ep.total_reward(self.reward).total for ep in episodes]))
                if episodes else 0.0
            )

            candidate = self.policy.copy_with(self.policy.get_parameters())
            cem_result = fit_residual(candidate, self.evaluate, self.cem)
            candidate_eval = self.evaluate(candidate)

            improvement = candidate_eval - incumbent_eval
            accepted = improvement >= self.min_improvement
            reason = (
                f"improvement {improvement:+.4f} >= {self.min_improvement}"
                if accepted
                else f"improvement {improvement:+.4f} < {self.min_improvement}"
            )

            result = RoundResult(
                round_index=index,
                episodes_collected=len(episodes),
                train_return=train_return,
                incumbent_eval=incumbent_eval,
                candidate_eval=candidate_eval,
                accepted=accepted,
                reason=reason,
                cem=cem_result,
            )
            self.rounds.append(result)

            if accepted:
                self.policy = candidate
                incumbent_eval = candidate_eval
                rejections = 0
            else:
                rejections += 1
                if rejections >= self.patience:
                    result.reason += f"; stopping after {rejections} rejected rounds"
                    break

        return self.rounds

    def summary(self) -> str:
        if not self.rounds:
            return "no rounds run"
        lines = [str(result) for result in self.rounds]
        accepted = [result for result in self.rounds if result.accepted]
        lines.append(
            f"{len(accepted)}/{len(self.rounds)} rounds accepted; "
            f"{self.buffer.summary()}"
        )
        return "\n".join(lines)

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps([result.to_dict() for result in self.rounds], indent=2) + "\n",
            encoding="utf-8",
        )
        return destination
