"""Request-local control observations for the model, independent of execution status."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Literal

from gateway.executor.screen import NO_EFFECT_NOTE, history_parts

State = Literal["on", "off", "busy", "unknown"]


@dataclass(frozen=True)
class ActionObservation:
    action_id: int
    step: int
    received: bool
    field: Literal["checked", "pressed"] | None
    before: State
    after: State
    current: State | Literal["gone"]

    @property
    def changed(self) -> bool:
        return (
            self.received
            and self.before in ("on", "off")
            and self.after in ("on", "off")
            and self.before != self.after
        )

    def annotate(
        self,
        line: str,
        *,
        latest: bool = True,
        recheck: str = ". Result unconfirmed. Recheck the screen before finishing.",
    ) -> str:
        """Annotate a copy of the matching history line, never the loop detector's input."""
        action, note = history_parts(line)
        delivery = "click event observed" if self.received else "delivery unknown"
        detail = f"#{self.action_id} {delivery}"
        if self.field:
            if self.current == "gone":
                detail += "; control no longer present"
            elif latest and self.changed and self.current == self.before:
                detail += f"; {self.field} now {self.current}. The change did not persist. Recheck the requested state before finishing."
            elif latest and self.received and self.current == "unknown":
                detail += f"; {self.field} now unknown{recheck}"
            else:
                detail += (
                    f"; {self.field} {self.before} -> {self.after}; now {self.current}"
                )
            if (
                self.changed
                and self.after == self.current
                and (note == NO_EFFECT_NOTE or note.startswith(NO_EFFECT_NOTE + "   "))
            ):
                note = note.removeprefix(NO_EFFECT_NOTE).removeprefix("   ")
        else:
            detail += "; state unknown"
        return "   ".join(filter(None, (action, note, detail)))


@dataclass(frozen=True)
class VisibleControl:
    """A currently visible control, independent of any past click's outcome."""

    x: float
    y: float
    name: str
    state: Literal["on", "off"]
    field: Literal["checked", "pressed"]


@dataclass(frozen=True)
class ClickReading:
    index: int
    line: str
    observation: ActionObservation
    latest: bool
    visible: VisibleControl | None

    @property
    def unresolved(self) -> bool:
        return (
            self.latest
            and self.observation.received
            and self.observation.field is not None
            and self.observation.current == "unknown"
        )


def render_observations(
    history: list[str],
    readings: list[ClickReading],
    visible: list[VisibleControl] | None,
) -> list[str]:
    """Render only recorded actions in the visible history; leave dispatch and loop detection untouched."""
    # Note (Ziyue Tao): filter only this view. A later look may reveal that a change reverted.
    selected = []
    for reading in readings:
        observation = reading.observation
        if observation.received and observation.field is None:
            continue
        if (
            reading.latest
            and observation.changed
            and observation.after == observation.current
            and "NO EFFECT:" not in history[reading.index]
        ):
            continue
        selected.append(reading)
    shown = history.copy()
    pending = [reading for reading in selected if reading.unresolved]
    if visible is not None and all(reading.visible is not None for reading in pending):
        visible.extend(
            reading.visible for reading in pending if reading.visible is not None
        )
    else:
        pass
    reminders = ", ".join(f"#{reading.observation.action_id}" for reading in pending)
    for _, group in groupby(selected, key=lambda reading: reading.observation.step):
        batch = list(group)
        last = batch[-1]
        # Note (Ziyue Tao): the page diff covers the entire step, even when the last click missed.
        screen = history[last.index][len(last.line) :].removeprefix("   ")
        separate = (
            len(batch) > 1
            and all(reading.unresolved for reading in batch)
            and last.index - batch[0].index == len(batch) - 1
            and all(history[reading.index] == reading.line for reading in batch[:-1])
            and screen.startswith(
                (
                    "NEW ON THE PAGE:",
                    "GONE FROM THE PAGE:",
                    "NO EFFECT:",
                    "SMALL CHANGE:",
                )
            )
        )
        for reading in batch:
            line = reading.line if separate else history[reading.index]
            if reading.unresolved and len(pending) > 1:
                cue = (
                    f". Recheck {reminders} before finishing."
                    if reading is pending[-1]
                    else ""
                )
                shown[reading.index] = reading.observation.annotate(line, recheck=cue)
            else:
                shown[reading.index] = reading.observation.annotate(
                    line, latest=reading.latest
                )
        if separate:
            shown[last.index] += f"\nScreen after this group: {screen}"
        else:
            pass
    return shown
