"""Request-local control observations for the model, independent of execution status."""

from __future__ import annotations

from dataclasses import dataclass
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
    current: State

    def annotate(self, line: str) -> str:
        """Annotate a copy of the matching history line, never the loop detector's input."""
        action, note = history_parts(line)
        delivery = "click event observed" if self.received else "delivery unknown"
        detail = f"#{self.action_id} {delivery}"
        if self.field:
            detail += (
                f"; {self.field} {self.before} -> {self.after}; now {self.current}"
            )
            if (
                self.received
                and self.before in ("on", "off")
                and self.after in ("on", "off")
                and self.before != self.after == self.current
                and (note == NO_EFFECT_NOTE or note.startswith(NO_EFFECT_NOTE + "   "))
            ):
                note = note.removeprefix(NO_EFFECT_NOTE).removeprefix("   ")
        else:
            detail += "; state unknown"
        return "   ".join(filter(None, (action, note, detail)))
