"""Deterministic claim/event reconciliation within one judged observation (no model calls)."""
import re
import unicodedata


def tokens(text):
    """Ignore spacing, case and punctuation; retain words, numbers and numeric signs."""
    text = unicodedata.normalize('NFKC', text or '').casefold()
    text = text.translate(str.maketrans({'–': '-', '−': '-', '’': "'", '‘': "'"}))
    return tuple(re.findall(r"\w+|[+-](?=\d)", text))


def same_text(evidence, claim):
    """Nonempty equal tokens, or containment with at least three tokens."""
    a, b = tokens(evidence), tokens(claim)
    if len(a) > len(b):
        a, b = b, a
    if a and a == b:
        return True
    return len(a) >= 3 and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def reconcile_claims(events, claims):
    """Return copies; caller supplies one judge/run/observation and the fixed scope.

    Multiple matching events establish linkage without choosing an arbitrary event ID.
    """
    rows = []
    for claim in claims:
        c = dict(claim)
        eligible = [e for e in events if e.get('reported') == 1
                    and e.get('gimmick') and e.get('gimmick') == c.get('gimmick')]
        ids = sorted({int(e['gt_event_id']) for e in eligible
                      if same_text(e.get('evidence'), c.get('claim'))})
        if c['classification'] != 'linked' and ids:
            c['classification'] = 'linked'
            c['gt_event_id'] = ids[0] if len(ids) == 1 else None
        rows.append(c)
    return rows
