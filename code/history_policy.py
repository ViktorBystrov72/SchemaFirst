"""Select a first-block proposal from eight earlier DFlash logs.

All records must come from other requests to the same model, drafter and
output format. A decision is reused on new requests. No labels, timings,
target logits or SchemaFirst executions are inputs to this rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Observation:
    """Token IDs include the anchor. Accepted excludes it and the bonus token.

    'proposal' is clipped to the actual verification width. 'output' must
    cover at least that length unless DFlash stopped sooner. Use emitted IDs
    across as many steps as necessary. Preserve the stop ID if present.
    """

    proposal: tuple[int, ...]
    output: tuple[int, ...]
    accepted: int

    def __post_init__(self) -> None:
        if type(self.accepted) is not int or self.accepted < 0:
            raise ValueError("Invalid number of accepted DFlash candidates")
        for group, minimum in ((self.proposal, 2), (self.output, 1)):
            if not isinstance(group, tuple) or len(group) < minimum:
                raise ValueError("Expected tuples of token IDs including an anchor")
            if any(type(token) is not int or token < 0 for token in group):
                raise ValueError("Token IDs must be nonnegative integers")
        if len(self.output) < len(self.proposal) and self.accepted >= len(self.output):
            raise ValueError("An early stop cannot precede an accepted token")

    @property
    def eligible(self) -> bool:
        return len(self.output) > 1 and self.output[0] == self.proposal[0]

    def matches(self) -> int:
        """Estimate S acceptance. Use only the contiguous prefix after the anchor."""
        if not self.eligible:
            return 0
        length = 0
        for proposed, emitted in zip(self.proposal[1:], self.output[1:]):
            if proposed != emitted:
                break
            length += 1
        return length


def choose_from_history(
    observations: Sequence[Observation], *, length_only: bool = False
) -> bool:
    """True selects S. A tie selects S only if at least one anchor matched."""
    if len(observations) != 8:
        raise ValueError("Use one observation from each of eight other groups")
    usable, advantage = False, 0
    for row in observations:
        if row.eligible:
            usable = True
            available = len(row.proposal) - 1 if length_only else row.matches()
            advantage += available - row.accepted
    return usable and advantage >= 0
