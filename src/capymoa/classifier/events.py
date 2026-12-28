"""Events emitted by classifiers with event dispatchers.

:class:`~capymoa.classifier.GroCH` exposes an ``events`` attribute (a
:class:`~capymoa.events.Dispatcher`) that notifies subscribers whenever Concept
History lifecycle transitions occur (warnings, drifts, retrievals, insertions,
and evictions).

>>> from capymoa.classifier import GroCH, evaluate_classifier
>>> from capymoa.classifier.events import GroCHDriftEvent
>>> from capymoa.datasets import ElectricityTiny
>>>
>>> stream = ElectricityTiny()
>>> learner = GroCH(
...     schema=stream.get_schema(),
...     min_w_size_for_drift=2,
...     min_insertion_threshold=50,
...     random_seed=1,
... )
>>> recurring_steps = []
>>> _ = learner.events.subscribe(
...     GroCHDriftEvent,
...     lambda e: recurring_steps.append(e.instance_index)
...     if e.event_type == "RECURRING DRIFT"
...     else None,
... )
>>> _ = evaluate_classifier(stream, learner)
>>> recurring_steps
[1590, 1984]

Subscribe to :class:`GroCHEvent` to receive all Concept History lifecycle events,
or to a specific subclass to filter by transition stage.

Author and developer: Andrés L. Suárez-Cetrulo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from capymoa.events import Event


@dataclass
class GroCHEvent(Event):
    """Base event emitted by :class:`~capymoa.classifier.GroCH` via ``events``."""

    #: 1-based stream instance index at which the event occurred.
    instance_index: int
    #: Event subtype label (e.g. ``"WARNING-START"``, ``"RECURRING DRIFT"``, ``"INSERTION"``).
    event_type: str
    #: Current number of groups stored in Concept History.
    ch_size: int
    #: Matched or affected Concept History group identifier, if applicable.
    group_id: int | None = None
    #: Additional structured metadata associated with the event.
    details: dict[str, Any] = field(default_factory=dict)


class GroCHWarningStartEvent(GroCHEvent):
    """Emitted when GroCH enters a warning window."""


class GroCHDriftEvent(GroCHEvent):
    """Emitted when GroCH processes a drift signal (confirmed, recurring, early, or false alarm)."""


class GroCHRetrievalEvent(GroCHEvent):
    """Emitted when GroCH queries Concept History for a matching historical group."""


class GroCHInsertionEvent(GroCHEvent):
    """Emitted when GroCH evaluates or performs an insertion into Concept History."""


class GroCHEvictionEvent(GroCHEvent):
    """Emitted when GroCH evicts a historical classifier from a full group."""


__all__ = [
    "GroCHDriftEvent",
    "GroCHEvent",
    "GroCHEvictionEvent",
    "GroCHInsertionEvent",
    "GroCHRetrievalEvent",
    "GroCHWarningStartEvent",
]
