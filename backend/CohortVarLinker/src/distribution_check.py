"""Do the recorded value distributions support an identical/compatible verdict?

Post-processing on each matched pair, after the verdict is final. It reads only
the variable statistics loaded from the knowledge graph (EDA first and third
quartiles, stato:first_quartile / stato:third_quartile) and never changes the
verdict: the result is reported as ``distribution_check`` and
``distribution_note`` in the pair's Mapping Description.

Rule: apply the unit conversion the verdict implies (x1 when the units are the
same, absent, or the variables are dates) and test whether the interquartile
ranges of the two variables overlap. If the middle halves of the two cohorts
share no value, the values do not support the verdict (unit, scale or coding
mismatch). No threshold is tuned.

  confirmed     IQRs overlap after conversion
  contradicted  IQRs do not overlap -> check before merging
  unverified    quartiles missing on a side, or the units give no single factor
"""
from typing import Optional, Tuple

from .units import compare_units, EQUIVALENT, SCALABLE

CONFIRMED = "confirmed"
CONTRADICTED = "contradicted"
UNVERIFIED = "unverified"


def _quartiles(node) -> Optional[Tuple[float, float]]:
    stats = getattr(node, "statistics", None)
    if isinstance(stats, tuple):
        stats = stats[0] if stats else None
    q1, q3 = getattr(stats, "q1", None), getattr(stats, "q3", None)
    if q1 is None or q3 is None:
        return None
    try:
        q1, q3 = float(q1), float(q3)
    except (TypeError, ValueError):
        return None
    return (q1, q3) if q1 <= q3 else None


def _is_date(node) -> bool:
    return str(getattr(node, "data_type", "") or "").strip().lower() in ("date", "datetime")


def _factor(src, tgt) -> Tuple[Optional[float], str]:
    """Factor converting a source value to the target unit, or (None, reason)."""
    if _is_date(src) or _is_date(tgt):
        # Calendar parts (year, month) are never converted.
        return 1.0, "date parts, no conversion"
    su = str(getattr(src, "unit", "") or "").strip()
    tu = str(getattr(tgt, "unit", "") or "").strip()
    if not su and not tu:
        return 1.0, "no units"
    if not su or not tu:
        return None, "unit on one side only"
    cmp = compare_units(su, tu)
    if cmp.relation == EQUIVALENT:
        return 1.0, "same unit"
    if cmp.relation == SCALABLE and cmp.factor:
        return float(cmp.factor), f"units {su} -> {tu}"
    return None, f"units {su} vs {tu}: {cmp.relation}"


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def check_distribution(src, tgt) -> Optional[Tuple[str, str]]:
    """(distribution_check, distribution_note) for a pair, or None when the
    check does not apply (categorical variables)."""
    if getattr(src, "category_labels", None) or getattr(tgt, "category_labels", None):
        return None
    sq, tq = _quartiles(src), _quartiles(tgt)
    if sq is None or tq is None:
        missing = [side for side, q in (("source", sq), ("target", tq)) if q is None]
        return UNVERIFIED, f"No EDA quartiles in the graph for the {' and '.join(missing)}; not checked."
    factor, how = _factor(src, tgt)
    if factor is None:
        return UNVERIFIED, f"No single conversion factor ({how}); not checked."
    lo, hi = sq[0] * factor, sq[1] * factor
    t_lo, t_hi = tq
    ranges = (f"source Q1-Q3 [{_fmt(sq[0])}, {_fmt(sq[1])}]"
              + (f" x{factor:g} = [{_fmt(lo)}, {_fmt(hi)}]" if factor != 1.0 else "")
              + f" vs target Q1-Q3 [{_fmt(t_lo)}, {_fmt(t_hi)}] ({how})")
    if lo <= t_hi and t_lo <= hi:
        return CONFIRMED, f"EDA interquartile ranges overlap: {ranges}."
    return CONTRADICTED, (f"EDA interquartile ranges do not overlap: {ranges}. "
                          f"The values do not support this verdict; check before merging.")
