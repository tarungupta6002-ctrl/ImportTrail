/** Accessible SVG info tooltip supporting hover, keyboard focus, mobile tap, Escape, and edge clamping. */
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { InfoIcon } from './Icons';

interface Props {
  label: string;
  text: string;
}

const EDGE_MARGIN = 12;

export function InfoTooltip({ label, text }: Props) {
  const tooltipId = useId();
  const rootRef = useRef<HTMLSpanElement | null>(null);
  const tipRef = useRef<HTMLSpanElement | null>(null);
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [placement, setPlacement] = useState<{ side: 'top' | 'bottom'; shiftX: number }>({
    side: 'top',
    shiftX: 0,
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
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        close();
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, [close, open]);

  const recomputePosition = useCallback(() => {
    const tip = tipRef.current;
    const root = rootRef.current;
    if (!tip || !root) return;
    const rootRect = root.getBoundingClientRect();
    const tipWidth = tip.offsetWidth || 220;
    const tipHeight = tip.offsetHeight || 60;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    // Flip below trigger if there isn't enough room above.
    const side: 'top' | 'bottom' = rootRect.top < tipHeight + EDGE_MARGIN + 8 && vh - rootRect.bottom > rootRect.top
      ? 'bottom'
      : 'top';

    // Clamp horizontally so the popup never overflows past either screen edge.
    const centeredLeft = rootRect.left + rootRect.width / 2 - tipWidth / 2;
    const centeredRight = centeredLeft + tipWidth;
    let shiftX = 0;
    if (centeredLeft < EDGE_MARGIN) {
      shiftX = EDGE_MARGIN - centeredLeft;
    } else if (centeredRight > vw - EDGE_MARGIN) {
      shiftX = (vw - EDGE_MARGIN) - centeredRight;
    }
    setPlacement({ side, shiftX });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    recomputePosition();
    const onResize = () => recomputePosition();
    window.addEventListener('resize', onResize);
    window.addEventListener('scroll', onResize, true);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('scroll', onResize, true);
    };
  }, [open, recomputePosition]);

  return (
    <span
      ref={rootRef}
      className="info-tip-root"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => { if (!pinned) setOpen(false); }}
    >
      <button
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
      {open && (
        <span
          ref={tipRef}
          id={tooltipId}
          role="tooltip"
          className={`info-tip-popup info-tip-${placement.side}`}
          style={{ transform: `translateX(calc(-50% + ${Math.round(placement.shiftX)}px))` }}
        >
          {text}
        </span>
      )}
    </span>
  );
}
