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
    current: State | Literal["gone"]

    def annotate(self, line: str, *, latest: bool = True) -> str:
        """Annotate a copy of the matching history line, never the loop detector's input."""
        action, note = history_parts(line)
        delivery = "click event observed" if self.received else "delivery unknown"
        detail = f"#{self.action_id} {delivery}"
        if self.field:
            changed = (
                self.received
                and self.before in ("on", "off")
                and self.after in ("on", "off")
                and self.before != self.after
            )
            if self.current == "gone":
                detail += "; control no longer present"
            elif latest and changed and self.current == self.before:
                detail += f"; {self.field} now {self.current}. The change did not persist. Recheck the requested state before finishing."
            elif latest and self.received and self.current == "unknown":
                detail += f"; {self.field} now unknown. Result unconfirmed. Recheck the screen before finishing."
            else:
                detail += (
                    f"; {self.field} {self.before} -> {self.after}; now {self.current}"
                )
            if (
                changed
                and self.after == self.current
                and (note == NO_EFFECT_NOTE or note.startswith(NO_EFFECT_NOTE + "   "))
            ):
                note = note.removeprefix(NO_EFFECT_NOTE).removeprefix("   ")
        else:
            detail += "; state unknown"
        return "   ".join(filter(None, (action, note, detail)))
