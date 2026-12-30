"""Read click delivery and bounded, non-text control state in one browser document."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace

from gateway.executor.action_observation import ActionObservation
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page

logger = logging.getLogger(__name__)
ObservationScope = tuple[Page, tuple[int, int], int, float]
# Note (Ziyue Tao): observation is optional even when a page hangs. Bound both browser waits and retained targets.
READ_LIMIT_S = 0.1
MAX_TARGETS = 8

# Note (Ziyue Tao): a checkbox can already have its new value in a click handler. Sample on pointerdown.
WATCH = r"""([x, y]) => {
  const url = location.href;
  function target() {
    let hit = document.elementFromPoint(x,y);
    while (hit?.shadowRoot) {
      const child = hit.shadowRoot.elementFromPoint(x,y);
      if (!child || child === hit) break;
      hit = child;
    }
    const control = hit?.closest('label,button,input,select,textarea,a[href],[role=button],[role=checkbox],[role=radio],[role=switch],[aria-pressed]');
    return control instanceof HTMLLabelElement ? control.control : control;
  }
  const node = target();
  if (!node) return null;
  const parent = node.parentElement;
  const key = () => JSON.stringify([node.id,node.getAttribute('role'),node.getAttribute('aria-label'),node.getAttribute('type')]);
  const identity = key();
  const native = node.matches('input[type=checkbox],input[type=radio]');
  const field = native || node.matches('[role=checkbox],[role=radio],[role=switch]') ? 'checked'
              : node.hasAttribute('aria-pressed') ? 'pressed' : null;
  const root = node.getRootNode();
  const controls = 'button,input[type=checkbox],input[type=radio],[role=button],[role=checkbox],[role=radio],[role=switch],[aria-pressed]';
  function role(e) {
    return e.getAttribute('role') || (e.matches('input') ? e.type : 'button');
  }
  function name(e) {
    const labelled = (e.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean)
      .map(id => root.getElementById?.(id)?.textContent).join(' ').trim();
    const explicit = labelled || e.getAttribute('aria-label');
    const label = explicit || Array.from(e.labels || [], item => item.textContent).join(' ').trim();
    return (label || e.textContent.trim() || e.title || '')
      .replace(/\s+/g, ' ').trim();
  }
  const originalRole = field && role(node);
  const originalName = field && name(node);
  // Note (Ziyue Tao): a namesake already on the page is not evidence of a replacement.
  const existing = originalName && new WeakSet(root.querySelectorAll(controls));
  function current() {
    if (!field || node.isConnected) return read();
    if (existing) {
      for (const candidate of root.querySelectorAll(controls)) {
        if (!existing.has(candidate) && candidate.isConnected && role(candidate) === originalRole &&
            name(candidate) === originalName && !candidate.closest('[aria-hidden=true],[inert]') &&
            candidate.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) return 'unknown';
      }
    }
    return 'gone';
  }
  function read() {
    if (!field || url !== location.href || !node.isConnected || node.parentElement !== parent ||
        key() !== identity || target() !== node || node.matches(':disabled') || node.indeterminate ||
        !node.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}) ||
        node.closest('[inert],[aria-disabled=true],[aria-hidden=true]')) return 'unknown';
    if (node.closest('[aria-busy=true]')) return 'busy';
    const attr = node.getAttribute('aria-'+field);
    if (native && attr !== null && attr !== String(node.checked)) return 'unknown';
    const value = native ? String(node.checked) : attr;
    return value === 'true' ? 'on' : value === 'false' ? 'off' : 'unknown';
  }
  let before = 'unknown', down = false, received = false, ambiguous = false;
  const abort = new AbortController();
  const options = {capture:true, passive:true, signal:abort.signal};
  document.addEventListener('pointerdown', event => {
    if (!event.isTrusted) return;
    if (down || Math.abs(event.clientX-x)>1 || Math.abs(event.clientY-y)>1) ambiguous = true;
    down = true;
    before = read();
  }, options);
  document.addEventListener('click', event => {
    if (event.isTrusted && down && event.composedPath().includes(node)) received = true;
  }, options);
  const timer = setTimeout(close, 2000);
  function close() { clearTimeout(timer); abort.abort(); }
  return {node, current, close, url, finish() {
    close();
    if (ambiguous || !down || url !== location.href) return null;
    return {received,field,before,after:read()};
  }};
}"""


@dataclass
class BrowserObservations:
    scope: ObservationScope | None = None
    pending: JSHandle | None = None
    targets: dict[int, tuple[JSHandle, str, ActionObservation]] = field(
        default_factory=dict
    )

    async def aclose(self) -> None:
        handles = [entry[0] for entry in self.targets.values()]
        self.targets.clear()
        pending, self.pending = self.pending, None
        self.scope = None
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                if pending is not None:
                    handles.append(pending)
                    try:
                        await pending.evaluate("o=>o?.close()")
                    except PlaywrightError as error:
                        logger.debug("Closing click listener: %s", error)
                if handles:
                    await asyncio.gather(*(handle.dispose() for handle in handles))
        except (PlaywrightError, TimeoutError) as error:
            logger.debug("Closing action observations: %s", error)

    async def begin(self, scope: ObservationScope, point: tuple[float, float]) -> None:
        if self.scope != scope or self.pending is not None:
            await self.aclose()
            self.scope = scope
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                self.pending = await scope[0].evaluate_handle(WATCH, list(point))
        except (PlaywrightError, TimeoutError) as error:
            logger.debug("Starting click observation: %s", error)

    async def finish(
        self, scope: ObservationScope, action_id: int, step: int, index: int, line: str
    ) -> None:
        handle = self.pending
        if handle is None or self.scope != scope:
            return
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                result = await handle.evaluate("o=>o?.finish()")
                self.pending = None
                if not (
                    isinstance(result, dict)
                    and isinstance(result.get("received"), bool)
                    and result.get("field") in ("checked", "pressed", None)
                    and result.get("before") in ("on", "off", "busy", "unknown")
                    and result.get("after") in ("on", "off", "busy", "unknown")
                ):
                    await handle.dispose()
                    return
                observation = ActionObservation(
                    action_id,
                    step,
                    result["received"],
                    result.get("field"),
                    result["before"],
                    result["after"],
                    "unknown",
                )
                self.targets[index] = (handle, line, observation)
                if len(self.targets) > MAX_TARGETS:
                    oldest = next(iter(self.targets))
                    await self.targets.pop(oldest)[0].dispose()
        except (PlaywrightError, TimeoutError) as error:
            logger.debug("Finishing click observation: %s", error)
            await self.aclose()

    async def feedback(self, scope: ObservationScope, history: list[str]) -> list[str]:
        """Preview and normal requests read the same evidence without consuming it."""
        if self.scope != scope or not self.targets:
            return history
        indices = list(self.targets)
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                readings = await scope[0].evaluate(
                    """items => items.every(o => o.url === location.href) ? items.map((o, i) => [
                        o.current(), !items.slice(i + 1).some(next => next.node === o.node)
                    ]) : null""",
                    [entry[0] for entry in self.targets.values()],
                )
        except (PlaywrightError, TimeoutError) as error:
            logger.debug("Refreshing click observations: %s", error)
            return history
        if (
            self.scope != scope
            or indices != list(self.targets)
            or not isinstance(readings, list)
            or len(readings) != len(indices)
            or any(
                not isinstance(item, list)
                or len(item) != 2
                or item[0] not in ("on", "off", "busy", "unknown", "gone")
                or not isinstance(item[1], bool)
                for item in readings
            )
        ):
            return history
        shown = history.copy()
        for index, (value, latest) in zip(indices, readings, strict=True):
            _, line, observation = self.targets[index]
            if index < len(history) and (
                history[index] == line or history[index].startswith(line + "   ")
            ):
                shown[index] = replace(observation, current=value).annotate(
                    history[index], latest=latest
                )
        return shown
