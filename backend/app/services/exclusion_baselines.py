"""English prefix rules applied only to recognized, clause-local titles."""

import re

from .query_sentiment import find_titles, normalize_text, split_clauses

RULE_VERSION = "en-direct-v1"
REJECTION = re.compile(
    r"\b(?:hate[ds]?|dislike[ds]?|did(?: not|n't) like|do(?: not|n't) recommend)"
    r"\s+(?:(?:the )?(?:movie|film)\s+)?$",
    re.IGNORECASE,
)
NEGATED = re.compile(r"\b(?:not|never|don't|didn't|doesn't|can't)\s+(?:really\s+)?$", re.I)
CONTINUATION = re.compile(r"\s+(?:and|or|nor)\s+", re.I)


def mention_ids(query, index, *, rule_based):
    text = normalize_text(query)
    matches = find_titles(text, index)
    if not rule_based:
        return {mid for _, _, entry in matches for mid in entry["ids"]}

    excluded = set()
    spans = [(start, end) for start, end, _ in matches]
    for left, right in split_clauses(text, spans):
        cursor = left
        rejected = False
        for start, end, entry in matches:
            if start < left or end > right:
                continue
            gap = text[cursor:start]
            cue = REJECTION.search(gap)
            if cue:
                rejected = not NEGATED.search(gap[:cue.start()])
            else:
                rejected = rejected and bool(CONTINUATION.fullmatch(gap))
            if rejected:
                excluded.update(entry["ids"])
            cursor = end
    return excluded
