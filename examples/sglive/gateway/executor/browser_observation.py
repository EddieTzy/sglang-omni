"""Read click delivery and bounded, non-text control state in one browser document."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace

from gateway.executor.action_observation import (
    ActionObservation,
    ClickReading,
    VisibleControl,
    render_observations,
)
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
  function hitAt(x, y) {
    let hit = document.elementFromPoint(x,y);
    while (hit?.shadowRoot) {
      const child = hit.shadowRoot.elementFromPoint(x,y);
      if (!child || child === hit) break;
      hit = child;
    }
    return hit;
  }
  function target(x, y) {
    const control = hitAt(x,y)?.closest('label,button,input,select,textarea,a[href],[role=button],[role=checkbox],[role=radio],[role=switch],[aria-pressed]');
    return control instanceof HTMLLabelElement ? control.control : control;
  }
  const node = target(x,y);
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
  const up = e => e.assignedSlot || e.parentElement || e.getRootNode().host;
  const groupOf = e => e.parentElement?.closest('fieldset,[role=group],[role=radiogroup],[role=row],[role=region]');
  function groupName(e) {
    const group = groupOf(e);
    if (!group) return '';
    if (group.hasAttribute('aria-label') || group.hasAttribute('aria-labelledby')) return name(group);
    return group.querySelector(':scope > legend')?.innerText.trim() || '';
  }
  function identityOf(e) {
    const marks=[];
    for (let p=e;p;p=up(p)) {
      const mark=['id','data-key','data-id','aria-rowindex','aria-posinset','name'].map(a=>p.getAttribute(a));
      if (mark.some(Boolean)) marks.push([p.tagName,...mark]);
    }
    return JSON.stringify([marks,e.tagName,e.getAttribute('type'),e instanceof HTMLInputElement?e.value:null]);
  }
  const originalRole = field && role(node);
  const originalGroup = field && groupName(node);
  const marks = field && identityOf(node);
  const parents=[];
  if (field) for(let p=parent;p;p=up(p)) parents.push(p);
  const hit = field && hitAt(x,y), box = hit && hit.getBoundingClientRect();
  const scrolls=[];
  if (hit) for(let p=hit;p;p=up(p)) {
    if (p!==document.scrollingElement) scrolls.push([p,p.scrollLeft,p.scrollTop]);
  }
  const left=scrollX, top=scrollY;
  function stillHit() {
    let dx=left-scrollX,dy=top-scrollY;
    for (const [p,sx,sy] of scrolls) {
      dx+=sx-p.scrollLeft;
      dy+=sy-p.scrollTop;
    }
    if (!dx && !dy) return target(x,y)===node;
    if (!hit.isConnected || node.getRootNode()!==root || identityOf(node)!==marks ||
        name(node)!==originalName || groupName(node)!==originalGroup) return false;
    let ancestor = node;
    for (const expected of parents) {
      ancestor = up(ancestor);
      if (ancestor !== expected) return false;
    }
    if (target(x,y)===node) return true;
    const now=hit.getBoundingClientRect();
    return now.width===box.width && now.height===box.height &&
      Math.abs(now.x-box.x-dx)<=0.5 && Math.abs(now.y-box.y-dy)<=0.5 &&
      hitAt(x+dx,y+dy)===hit && target(x+dx,y+dy)===node;
  }
  const originalName = field && name(node);
  // Note (Ziyue Tao): a namesake already on the page is not evidence of a replacement.
  const maxControls = 192;
  const nodes = originalName ? root.querySelectorAll(controls) : [];
  const original = nodes.length <= maxControls ? [...nodes] : [];
  const existing = new WeakSet(original);
  function matches(e) {
    return role(e)===originalRole && name(e).normalize('NFKC').toLowerCase()===originalName.normalize('NFKC').toLowerCase();
  }
  function unique(list) {
    const same=list.filter(matches);
    const group=same.filter(e=>groupName(e)===originalGroup);
    return group.length===1 && (same.length===1 || originalGroup && same.every(groupName)) ? group[0] : null;
  }
  const canLocate = originalName && root===document && unique(original)===node;
  function visible() {
    if (!canLocate || url!==location.href || node.isConnected) return null;
    const list=root.querySelectorAll(controls);
    if (list.length>maxControls) return null;
    const candidate=unique([...list]);
    if (!candidate || existing.has(candidate) || identityOf(candidate)!==marks ||
        !parents.find(p=>p.isConnected)?.contains(candidate) ||
        candidate.matches(':disabled') || candidate.indeterminate ||
        candidate.closest('[hidden],[inert],[aria-busy=true],[aria-hidden=true],[aria-disabled=true]') ||
        !candidate.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) return null;
    const rect=candidate.getBoundingClientRect();
    const cx=rect.left+rect.width/2,cy=rect.top+rect.height/2;
    if (rect.left<0 || rect.top<0 || rect.right>innerWidth || rect.bottom>innerHeight ||
        target(cx,cy)!==candidate) return null;
    const attr=candidate.getAttribute('aria-'+field);
    if (candidate.hasAttribute(field==='checked'?'aria-pressed':'aria-checked') ||
        (native && attr!==null && attr!==String(candidate.checked))) return null;
    const value=native?String(candidate.checked):attr;
    if (value!=='true' && value!=='false') return null;
    return {candidate, reading:[cx,cy,name(candidate),value==='true'?'on':'off']};
  }
  let frame=null;
  function clearFrame() {
    if (!frame) return;
    frame.observer.disconnect();
    frame.abort.abort();
    clearTimeout(frame.timer);
    frame=null;
  }
  function prepare(serial) {
    clearFrame();
    const view=visible();
    if (!view) return;
    const abort=new AbortController();
    const observer=new MutationObserver(clearFrame);
    observer.observe(document,{subtree:true,childList:true,characterData:true,
      attributeFilter:['aria-checked','aria-pressed','aria-label','aria-labelledby','aria-busy',
        'aria-disabled','aria-hidden','checked','disabled','id','name','role','type','data-key','data-id']});
    for (const event of ['input','change','scroll','resize'])
      window.addEventListener(event,clearFrame,{capture:true,signal:abort.signal});
    frame={serial,view,abort,observer,timer:setTimeout(clearFrame,2000)};
  }
  function snapshot(serial) {
    if (!frame || serial!==frame.serial) return null;
    const now=visible();
    if (frame.observer.takeRecords().length || !now || now.candidate!==frame.view.candidate ||
        JSON.stringify(now.reading)!==JSON.stringify(frame.view.reading)) {
      clearFrame();
      return null;
    }
    return now.reading;
  }
  function current() {
    if (!field || node.isConnected) return read(true);
    if (originalName) {
      for (const candidate of root.querySelectorAll(controls)) {
        if (!existing.has(candidate) && candidate.isConnected && role(candidate) === originalRole &&
            name(candidate) === originalName && !candidate.closest('[aria-hidden=true],[inert]') &&
            candidate.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) return 'unknown';
      }
    }
    return 'gone';
  }
  function read(refresh=false) {
    if (!field || url !== location.href || !node.isConnected || node.parentElement !== parent ||
        key() !== identity || (refresh ? !stillHit() : target(x,y)!==node) || node.matches(':disabled') || node.indeterminate ||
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
  return {node, current, close, url, prepare, snapshot, clearFrame, finish() {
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

    revision: int = 0
    frame: bytes | None = None

    async def before_capture(self, scope: ObservationScope) -> int | None:
        """Sample possible replacements before the screenshot used by a decision."""
        self.frame = None
        self.revision += 1
        serial = self.revision
        handles = [
            h
            for h, _, observation in self.targets.values()
            if observation.field and observation.received
        ]
        if scope != self.scope or not handles:
            return None
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                await scope[0].evaluate(
                    "([items,serial])=>items.forEach(o=>o.prepare(serial))",
                    [handles, serial],
                )
        except (PlaywrightError, TimeoutError) as error:
            logger.debug(f"Preparing current control readings: {error}")
            return None
        return serial

    async def aclose(self) -> None:
        self.revision += 1
        self.frame = None
        handles = [entry[0] for entry in self.targets.values()]
        self.targets.clear()
        pending, self.pending = self.pending, None
        scope, self.scope = self.scope, None
        if handles and scope:
            try:
                async with asyncio.timeout(READ_LIMIT_S):
                    await scope[0].evaluate(
                        "items=>items.forEach(o=>o.clearFrame())", handles
                    )
            except (PlaywrightError, TimeoutError) as error:
                logger.debug(f"Closing frame listeners: {error}")
        else:
            pass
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
        self.revision += 1
        self.frame = None
        if self.scope != scope or self.pending is not None:
            closing = self.revision + 1
            await self.aclose()
            if self.revision != closing:
                return
            self.scope = scope
        revision = self.revision
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                handle = await scope[0].evaluate_handle(WATCH, list(point))
                if revision == self.revision:
                    self.pending = handle
                else:
                    await handle.evaluate("o=>o?.close()")
                    await handle.dispose()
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
                if handle is not self.pending:
                    return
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
            if handle is self.pending:
                await self.aclose()

    async def feedback(
        self,
        scope: ObservationScope,
        history: list[str],
        *,
        shot: bytes | None = None,
        visible: list[VisibleControl] | None = None,
    ) -> list[str]:
        """Preview and normal requests read the same evidence without consuming it."""
        if self.scope != scope or not self.targets:
            return history
        revision = self.revision
        serial = revision if shot is not None and self.frame is shot else None
        indices = list(self.targets)
        try:
            async with asyncio.timeout(READ_LIMIT_S):
                readings = await scope[0].evaluate(
                    """([items,serial]) => items.every(o => o.url === location.href) ? items.map((o, i) => [
                        o.current(), !items.slice(i + 1).some(next => next.node === o.node), serial === null ? null : o.snapshot(serial)
                    ]) : null""",
                    [[entry[0] for entry in self.targets.values()], serial],
                )
        except (PlaywrightError, TimeoutError) as error:
            logger.debug("Refreshing click observations: %s", error)
            return history
        if (
            self.scope != scope
            or revision != self.revision
            or indices != list(self.targets)
            or not isinstance(readings, list)
            or len(readings) != len(indices)
            or any(
                not isinstance(item, list)
                or len(item) != 3
                or item[0] not in ("on", "off", "busy", "unknown", "gone")
                or not isinstance(item[1], bool)
                for item in readings
            )
        ):
            return history
        matched = []
        for index, (value, latest, control) in zip(indices, readings, strict=True):
            _, line, observation = self.targets[index]
            if not (
                max(0, len(history) - 12) <= index < len(history)
                and (history[index] == line or history[index].startswith(line + "   "))
            ):
                continue
            current = None
            if (
                serial is not None
                and observation.field
                and isinstance(control, list)
                and len(control) == 4
                and all(
                    type(n) in (int, float) and 0 <= n <= 100000 for n in control[:2]
                )
                and isinstance(control[2], str)
                and control[2]
                and len(control[2]) <= 90
                and control[3] in ("on", "off")
            ):
                current = VisibleControl(*control, observation.field)
            else:
                pass
            matched.append(
                ClickReading(
                    index, line, replace(observation, current=value), latest, current
                )
            )
        return render_observations(history, matched, visible)
