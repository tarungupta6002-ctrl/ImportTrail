/** Accessible SVG info tooltip with collision-aware placement, directional arrow, and full keyboard/touch support. */
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { InfoIcon } from './Icons';

interface Props {
  label: string;
  text: string;
}

type Side = 'right' | 'bottom' | 'top' | 'left';
interface Position {
  side: Side;
  left: number;
  top: number;
  arrowOffset: number;
  maxWidth: number;
}

const EDGE = 12;
const GAP = 10;
const DEFAULT_MAX_W = 260;
const WIDE_MAX_W = 480;
const MIN_SIDE_W = 160;
const HARD_OBSTACLE_SELECTOR = '[role="tablist"], [role="tab"], input, select, textarea, button, a[href]';
const SOFT_OBSTACLE_SELECTOR = 'label, p, h1, h2, h3, h4';

function overlapArea(a: DOMRect | { left: number; top: number; right: number; bottom: number }, b: DOMRect): number {
  const x = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
  const y = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  return x * y;
}

function measurePopup(tip: HTMLElement, maxWidth: number): { w: number; h: number } {
  const prev = tip.style.maxWidth;
  tip.style.maxWidth = `${Math.round(maxWidth)}px`;
  const w = Math.min(tip.offsetWidth || 220, maxWidth);
  const h = tip.offsetHeight || 56;
  tip.style.maxWidth = prev;
  return { w, h };
}

function computeBestPosition(
  triggerRect: DOMRect,
  tip: HTMLElement,
  triggerEl: HTMLElement,
): Position {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const cx = triggerRect.left + triggerRect.width / 2;
  const cy = triggerRect.top + triggerRect.height / 2;
  const defaultMaxW = Math.min(DEFAULT_MAX_W, vw - EDGE * 2);

  const hardObstacles: DOMRect[] = [];
  for (const el of document.querySelectorAll<HTMLElement>(HARD_OBSTACLE_SELECTOR)) {
    if (el === triggerEl || el.closest('.info-tip-popup')) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;
    hardObstacles.push(r);
  }

  const softObstacles: DOMRect[] = [];
  for (const el of document.querySelectorAll<HTMLElement>(SOFT_OBSTACLE_SELECTOR)) {
    if (el.closest('.info-tip-popup')) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (r.bottom < 0 || r.top > vh || r.right < 0 || r.left > vw) continue;
    softObstacles.push(r);
  }

  const sizeCache = new Map<number, { w: number; h: number }>();
  const getSize = (maxW: number) => {
    const key = Math.round(maxW);
    if (!sizeCache.has(key)) sizeCache.set(key, measurePopup(tip, key));
    return sizeCache.get(key)!;
  };

  const availRight = vw - EDGE - (triggerRect.right + GAP);
  const availLeft = triggerRect.left - GAP - EDGE;
  const sideOrder: Side[] = ['right', 'top', 'bottom', 'left'];
  const alignments = ['center', 'start', 'end'] as const;

  let best: { score: number; pos: Position } | null = null;

  for (const side of sideOrder) {
    const widths = [defaultMaxW];
    if (side === 'right') {
      if (availRight >= MIN_SIDE_W && availRight < defaultMaxW) widths.push(Math.floor(availRight));
      const wideW = Math.min(WIDE_MAX_W, Math.floor(availRight));
      if (wideW > defaultMaxW + 40) widths.push(wideW);
    } else if (side === 'left') {
      if (availLeft >= MIN_SIDE_W && availLeft < defaultMaxW) widths.push(Math.floor(availLeft));
      const wideW = Math.min(WIDE_MAX_W, Math.floor(availLeft));
      if (wideW > defaultMaxW + 40) widths.push(wideW);
    }

    for (const maxWidth of widths) {
      const { w: tipW, h: tipH } = getSize(maxWidth);
      const shrinkPenalty = maxWidth < defaultMaxW
        ? (defaultMaxW - maxWidth) * 0.4
        : maxWidth > defaultMaxW
          ? (maxWidth - defaultMaxW) * 0.08
          : 0;

      for (const align of alignments) {
        let rawLeft = 0;
        let rawTop = 0;
        let fits = true;

        if (side === 'right' || side === 'left') {
          rawLeft = side === 'right' ? triggerRect.right + GAP : triggerRect.left - GAP - tipW;
          fits = side === 'right' ? rawLeft + tipW <= vw - EDGE : rawLeft >= EDGE;
          rawTop = align === 'center'
            ? cy - tipH / 2
            : align === 'start'
              ? triggerRect.top - 4
              : triggerRect.bottom + 4 - tipH;
        } else {
          rawTop = side === 'bottom' ? triggerRect.bottom + GAP : triggerRect.top - GAP - tipH;
          fits = side === 'bottom' ? rawTop + tipH <= vh - EDGE : rawTop >= EDGE;
          rawLeft = align === 'center'
            ? cx - tipW / 2
            : align === 'start'
              ? triggerRect.left - 10
              : triggerRect.right + 10 - tipW;
        }

        const left = Math.max(EDGE, Math.min(vw - EDGE - tipW, rawLeft));
        const top = Math.max(EDGE, Math.min(vh - EDGE - tipH, rawTop));
        const candidate = { left, top, right: left + tipW, bottom: top + tipH };

        let hardCollision = 0;
        for (const obs of hardObstacles) hardCollision += overlapArea(candidate, obs);
        let softCollision = 0;
        for (const obs of softObstacles) softCollision += overlapArea(candidate, obs);

        const selfOverlap = overlapArea(candidate, triggerRect);
        const fitPenalty = fits ? 0 : 10_000_000;
        const alignBias = align === 'center' ? 0 : 3;
        const sideBias = sideOrder.indexOf(side) * 5;
        // Keep arrow within the rounded box corners and aligned cleanly with the trigger.
        const arrowOffset = (side === 'top' || side === 'bottom')
          ? Math.max(12, Math.min(tipW - 12, cx - left))
          : Math.max(10, Math.min(tipH - 10, cy - top));

        const score = fitPenalty
          + selfOverlap * 500
          + hardCollision * 20
          + softCollision * 0.08
          + shrinkPenalty
          + alignBias
          + sideBias;

        if (!best || score < best.score) {
          best = { score, pos: { side, left, top, arrowOffset, maxWidth } };
        }
      }
    }
  }

  return best!.pos;
}

export function InfoTooltip({ label, text }: Props) {
  const tooltipId = useId();
  const rootRef = useRef<HTMLSpanElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const tipRef = useRef<HTMLSpanElement | null>(null);
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<Position>({
    side: 'right',
    left: EDGE,
    top: EDGE,
    arrowOffset: 14,
    maxWidth: DEFAULT_MAX_W,
  });

  const close = useCallback(() => {
    setOpen(false);
    setPinned(false);
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        close();
      }
    };
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node;
      if (rootRef.current?.contains(target) || tipRef.current?.contains(target)) return;
      close();
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, [close, open]);

  const recompute = useCallback(() => {
    const trigger = triggerRef.current;
    const tip = tipRef.current;
    if (!trigger || !tip) return;
    const rect = trigger.getBoundingClientRect();
    setPos(computeBestPosition(rect, tip, trigger));
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    recompute();
    window.addEventListener('resize', recompute);
    window.addEventListener('scroll', recompute, true);
    return () => {
      window.removeEventListener('resize', recompute);
      window.removeEventListener('scroll', recompute, true);
    };
  }, [open, recompute]);

  const arrowStyle = (pos.side === 'top' || pos.side === 'bottom')
    ? { left: `${Math.round(pos.arrowOffset)}px` }
    : { top: `${Math.round(pos.arrowOffset)}px` };

  const popup = open ? (
    <span
      ref={tipRef}
      id={tooltipId}
      role="tooltip"
      className={`info-tip-popup info-tip-${pos.side}`}
      style={{
        left: `${Math.round(pos.left)}px`,
        top: `${Math.round(pos.top)}px`,
        maxWidth: `${Math.round(pos.maxWidth)}px`,
      }}
    >
      <span className="info-tip-arrow" style={arrowStyle} aria-hidden="true" />
      {text}
    </span>
  ) : null;

  return (
    <span
      ref={rootRef}
      className="info-tip-root"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => { if (!pinned) setOpen(false); }}
    >
      <button
        ref={triggerRef}
        type="button"
        className="info-tip-trigger"
        aria-label={label}
        aria-expanded={open}
        aria-describedby={open ? tooltipId : undefined}
        onFocus={() => setOpen(true)}
        onBlur={() => { if (!pinned) setOpen(false); }}
        onClick={(event) => {
          event.stopPropagation();
          if (pinned) {
            close();
          } else {
            setPinned(true);
            setOpen(true);
          }
        }}
      >
        <InfoIcon width={14} height={14} />
      </button>
      {popup && typeof document !== 'undefined' ? createPortal(popup, document.body) : popup}
    </span>
  );
}
