"""Algorithmic phonetic glossary canonicalization (PhoneticCanon).

Purely derived from the active vocabulary list, English word frequency
(wordfreq), Metaphone/NYSIIS phonetic codes (jellyfish), and Levenshtein
similarity (rapidfuzz). No per-term hardcoded rules.

Three tiers:
- Tier 0 (exact): case/spacing/hyphen-stripped match on 1-4 word runs (or
  simple +s plural), longest glossary terms first.
- Tier 1 (phonetic): exact Metaphone match + high character similarity,
  protected by wordfreq so common English words are never rewritten.
  Single-word matches require len(sq(term)) >= 5, len(mp) >= 3,
  ch_sim >= 0.75, zipf_frequency < 3.2. Multi-word matches are capped at
  2 words and require len(sq(term)) >= 7, len(mp) >= 4, ch_sim >= 0.80,
  and that dropping either boundary word worsens similarity.
- Tier 2 (oov_fuzzy): single-word near-phonetic match (mp_dist <= 1,
  ch_sim >= 0.70, nysiis_sim >= 0.65) restricted to true OOV tokens
  (zipf_frequency == 0.0) and len(sq(term)) >= 5.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import jellyfish
from rapidfuzz.distance import Levenshtein
from wordfreq import zipf_frequency

from siren.schemas import TranscriptionResult, TranscriptionSegment

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_GAP_RE = re.compile(r"[\s-]*")

EXACT_MAX_WORDS = 4
PHONETIC_MAX_WORDS = 2
DEFAULT_SINGLE_ZIPF_CAP = 3.2


@functools.lru_cache(maxsize=8192)
def _cached_metaphone(text: str) -> str:
    return jellyfish.metaphone(text)


@functools.lru_cache(maxsize=8192)
def _cached_nysiis(text: str) -> str:
    return jellyfish.nysiis(text)


@functools.lru_cache(maxsize=8192)
def _cached_zipf(word: str) -> float:
    return float(zipf_frequency(word, "en"))


def squash(text: str) -> str:
    """Return casefolded letters/digits with spaces and punctuation stripped."""
    return "".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold()))


@dataclass(frozen=True)
class _PreparedTerm:
    term: str
    sq: str
    mp: str
    ny: str
    exact_forms: tuple[str, ...]
    max_len_diff: int
    prefix: str
    suffix: str


@dataclass(frozen=True)
class CanonicalEdit:
    orig: str
    repl: str
    tier: str


@dataclass
class _TokenState:
    words: list[re.Match[str]]
    folded: list[str]
    gaps_ok: list[bool]
    exact_spans: set[str]


def _tokenize(text: str) -> _TokenState:
    words = list(_WORD_RE.finditer(text))
    n_words = len(words)
    folded = [match.group().casefold() for match in words]
    gaps_ok = [
        _GAP_RE.fullmatch(text[words[k].end() : words[k + 1].start()]) is not None
        for k in range(n_words - 1)
    ]
    exact_spans: set[str] = set()
    for i in range(n_words):
        joined = folded[i]
        exact_spans.add(joined)
        limit = min(i + EXACT_MAX_WORDS, n_words)
        for j in range(i + 1, limit):
            if not gaps_ok[j - 1]:
                break
            joined += folded[j]
            exact_spans.add(joined)
    return _TokenState(
        words=words,
        folded=folded,
        gaps_ok=gaps_ok,
        exact_spans=exact_spans,
    )


def _strip_plural(sq: str, target_sq: str) -> tuple[str, bool]:
    if sq.endswith("s") and not target_sq.endswith("s") and len(sq) >= 4:
        return sq[:-1], True
    return sq, False


def _widen_span(
    text: str,
    start: int,
    end: int,
    info: _PreparedTerm,
    *,
    min_start: int = 0,
) -> tuple[int, int]:
    """Absorb adjacent text matching a term's leading/trailing non-word characters."""
    if (
        info.prefix
        and start - len(info.prefix) >= min_start
        and text[start - len(info.prefix) : start] == info.prefix
    ):
        start -= len(info.prefix)
    if info.suffix and text[end : end + len(info.suffix)] == info.suffix:
        end += len(info.suffix)
    return start, end


def _protected_word_indices(
    text: str,
    words: list[re.Match[str]],
    exact_term_set: frozenset[str] | set[str],
    *,
    max_words: int = EXACT_MAX_WORDS,
) -> set[int]:
    """Return word indices covered by any already-exact canonical glossary span."""
    if not exact_term_set:
        return set()
    protected: set[int] = set()
    n_words = len(words)
    for start_idx in range(n_words):
        end_limit = min(start_idx + max_words, n_words)
        for end_idx in range(start_idx, end_limit):
            span_text = text[words[start_idx].start() : words[end_idx].end()]
            if span_text in exact_term_set:
                protected.update(range(start_idx, end_idx + 1))
    return protected


class PhoneticCanon:
    """Compiled phonetic glossary canonicalizer for a fixed vocabulary list."""

    def __init__(
        self,
        terms: Sequence[str],
        *,
        allow_phonetic: bool = True,
        allow_oov_fuzzy: bool = True,
        allow_multiword_phonetic: bool = True,
        single_zipf_cap: float = DEFAULT_SINGLE_ZIPF_CAP,
    ) -> None:
        self._allow_phonetic = allow_phonetic
        self._allow_oov_fuzzy = allow_oov_fuzzy
        self._allow_multiword_phonetic = allow_multiword_phonetic
        self._single_zipf_cap = single_zipf_cap

        prepared: list[_PreparedTerm] = []
        exact_set: set[str] = set()
        for term in sorted(terms, key=lambda s: -len(squash(s))):
            norm_term = unicodedata.normalize("NFKC", term)
            term_words = list(_WORD_RE.finditer(norm_term))
            if not term_words:
                continue
            sq = "".join(match.group().casefold() for match in term_words)
            prefix = norm_term[: term_words[0].start()]
            suffix = norm_term[term_words[-1].end() :]
            exact_forms = (term,) if sq.endswith("s") else (term, term + "s")
            prepared.append(
                _PreparedTerm(
                    term=term,
                    sq=sq,
                    mp=_cached_metaphone(sq),
                    ny=_cached_nysiis(sq),
                    exact_forms=exact_forms,
                    max_len_diff=max(2, len(sq) // 3),
                    prefix=prefix,
                    suffix=suffix,
                )
            )
            exact_set.update(exact_forms)

        self._prepared: tuple[_PreparedTerm, ...] = tuple(prepared)
        self._phonetic_prepared: tuple[_PreparedTerm, ...] = tuple(
            info
            for info in prepared
            if len(info.sq) >= 5 and len(info.mp) >= 3
        )
        self._exact_term_set: frozenset[str] = frozenset(exact_set)

    @property
    def term_count(self) -> int:
        return len(self._prepared)

    def _match_phonetic_single(
        self,
        folded_word: str,
        info: _PreparedTerm,
    ) -> tuple[bool, bool, str]:
        target = info.sq
        sq, plural = _strip_plural(folded_word, target)
        if abs(len(sq) - len(target)) > info.max_len_diff:
            return False, False, ""

        word_zipf = _cached_zipf(folded_word)
        can_tier1 = word_zipf < self._single_zipf_cap
        can_tier2 = self._allow_oov_fuzzy and word_zipf == 0.0
        if not can_tier1 and not can_tier2:
            return False, False, ""

        mp_s = _cached_metaphone(sq)
        if mp_s == info.mp:
            ch_sim = Levenshtein.normalized_similarity(sq, target)
            if can_tier1 and ch_sim >= 0.75:
                return True, plural, "phonetic1"
            if can_tier2 and ch_sim >= 0.70:
                ny_sim = Levenshtein.normalized_similarity(
                    _cached_nysiis(sq), info.ny
                )
                if ny_sim >= 0.65:
                    return True, plural, "oov_fuzzy"
        elif can_tier2 and Levenshtein.distance(mp_s, info.mp) <= 1:
            ch_sim = Levenshtein.normalized_similarity(sq, target)
            if ch_sim >= 0.70:
                ny_sim = Levenshtein.normalized_similarity(
                    _cached_nysiis(sq), info.ny
                )
                if ny_sim >= 0.65:
                    return True, plural, "oov_fuzzy"
        return False, False, ""

    def _match_phonetic_pair(
        self,
        first_folded: str,
        second_folded: str,
        info: _PreparedTerm,
    ) -> tuple[bool, bool, str]:
        target = info.sq
        if (
            not self._allow_multiword_phonetic
            or len(target) < 7
            or len(info.mp) < 4
        ):
            return False, False, ""

        raw_sq = first_folded + second_folded
        sq, plural = _strip_plural(raw_sq, target)
        if abs(len(sq) - len(target)) > info.max_len_diff:
            return False, False, ""

        if _cached_metaphone(sq) != info.mp:
            return False, False, ""

        ch_sim = Levenshtein.normalized_similarity(sq, target)
        if ch_sim < 0.80:
            return False, False, ""

        # Boundary-word contribution check: dropping either word must worsen similarity.
        if (
            Levenshtein.normalized_similarity(second_folded, target) >= ch_sim
            or Levenshtein.normalized_similarity(first_folded, target) >= ch_sim
        ):
            return False, False, ""

        return True, plural, "phonetic_mw"

    def _run_exact_pass(
        self,
        current: str,
        edits: list[CanonicalEdit],
    ) -> tuple[str, _TokenState]:
        state = _tokenize(current)
        if not state.words:
            return current, state

        protected: set[int] = set()
        seen_longer_exact: set[str] = set()
        protected_dirty = False

        for info in self._prepared:
            target = info.sq
            plural_target = "" if target.endswith("s") else target + "s"
            has_candidate = target in state.exact_spans or (
                bool(plural_target) and plural_target in state.exact_spans
            )
            if not has_candidate:
                seen_longer_exact.update(info.exact_forms)
                protected_dirty = True
                continue

            words = state.words
            folded = state.folded
            gaps_ok = state.gaps_ok
            n_words = len(words)
            if protected_dirty and seen_longer_exact:
                protected = _protected_word_indices(current, words, seen_longer_exact)
                protected_dirty = False

            spans: list[tuple[int, int, str, str]] = []
            i = 0
            while i < n_words:
                for j in range(min(i + EXACT_MAX_WORDS, n_words) - 1, i - 1, -1):
                    if any(k in protected for k in range(i, j + 1)):
                        continue
                    if any(not gaps_ok[k] for k in range(i, j)):
                        continue
                    raw_sq = (
                        folded[i] if i == j else "".join(folded[i : j + 1])
                    )
                    if raw_sq == target:
                        plural = False
                    elif plural_target and raw_sq == plural_target:
                        plural = True
                    else:
                        continue
                    span_start, span_end = _widen_span(
                        current,
                        words[i].start(),
                        words[j].end(),
                        info,
                        min_start=spans[-1][1] if spans else 0,
                    )
                    orig = current[span_start:span_end]
                    if orig in info.exact_forms:
                        # Already canonical; mark words protected for shorter terms.
                        protected.update(range(i, j + 1))
                        i = j
                        break
                    repl = info.term + ("s" if plural else "")
                    spans.append((span_start, span_end, orig, repl))
                    i = j
                    break
                i += 1

            seen_longer_exact.update(info.exact_forms)
            if spans:
                for start, end, orig, repl in reversed(spans):
                    current = current[:start] + repl + current[end:]
                    edits.append(CanonicalEdit(orig=orig, repl=repl, tier="exact"))
                state = _tokenize(current)
                protected = _protected_word_indices(
                    current, state.words, seen_longer_exact
                )
                protected_dirty = False
            else:
                protected_dirty = True

        return current, state

    def _run_phonetic_pass(
        self,
        current: str,
        state: _TokenState,
        edits: list[CanonicalEdit],
    ) -> str:
        if not state.words or not self._phonetic_prepared:
            return current

        protected = _protected_word_indices(
            current, state.words, self._exact_term_set
        )

        for info in self._phonetic_prepared:
            words = state.words
            folded = state.folded
            gaps_ok = state.gaps_ok
            n_words = len(words)
            can_pair = (
                self._allow_multiword_phonetic
                and len(info.sq) >= 7
                and len(info.mp) >= 4
            )

            spans: list[tuple[int, int, str, str, str]] = []
            i = 0
            while i < n_words:
                if i in protected:
                    i += 1
                    continue

                matched = False
                if (
                    can_pair
                    and i + 1 < n_words
                    and (i + 1) not in protected
                    and gaps_ok[i]
                ):
                    span_start, span_end = _widen_span(
                        current,
                        words[i].start(),
                        words[i + 1].end(),
                        info,
                        min_start=spans[-1][1] if spans else 0,
                    )
                    orig = current[span_start:span_end]
                    if orig not in info.exact_forms:
                        ok, plural, tier = self._match_phonetic_pair(
                            folded[i], folded[i + 1], info
                        )
                        if ok:
                            repl = info.term + ("s" if plural else "")
                            spans.append((span_start, span_end, orig, repl, tier))
                            i += 2
                            matched = True

                if not matched:
                    span_start, span_end = _widen_span(
                        current,
                        words[i].start(),
                        words[i].end(),
                        info,
                        min_start=spans[-1][1] if spans else 0,
                    )
                    orig = current[span_start:span_end]
                    if orig not in info.exact_forms:
                        ok, plural, tier = self._match_phonetic_single(folded[i], info)
                        if ok:
                            repl = info.term + ("s" if plural else "")
                            spans.append((span_start, span_end, orig, repl, tier))
                    i += 1

            if spans:
                for start, end, orig, repl, tier in reversed(spans):
                    current = current[:start] + repl + current[end:]
                    edits.append(CanonicalEdit(orig=orig, repl=repl, tier=tier))
                state = _tokenize(current)
                if not state.words:
                    break
                protected = _protected_word_indices(
                    current, state.words, self._exact_term_set
                )

        return current

    def canonicalize_with_edits(self, text: str) -> tuple[str, list[CanonicalEdit]]:
        if not text or not self._prepared:
            return text, []

        normalized = unicodedata.normalize("NFKC", text)
        edits: list[CanonicalEdit] = []

        current, state = self._run_exact_pass(normalized, edits)
        if self._allow_phonetic:
            current = self._run_phonetic_pass(current, state, edits)

        if not edits:
            return text, []
        return current, edits

    def canonicalize(self, text: str) -> str:
        updated, _ = self.canonicalize_with_edits(text)
        return updated

    def canonicalize_result(
        self, result: TranscriptionResult
    ) -> tuple[TranscriptionResult, list[CanonicalEdit]]:
        if not self._prepared:
            return result, []

        new_text, text_edits = self.canonicalize_with_edits(result.text)
        segment_edits: list[CanonicalEdit] = []
        new_segments: list[TranscriptionSegment] = []
        for segment in result.segments:
            seg_text, seg_edits = self.canonicalize_with_edits(segment.text)
            if seg_edits:
                segment_edits.extend(seg_edits)
                new_segments.append(segment.model_copy(update={"text": seg_text}))
            else:
                new_segments.append(segment)

        if not text_edits and not segment_edits:
            return result, []
        return (
            result.model_copy(update={"text": new_text, "segments": new_segments}),
            text_edits if text_edits else segment_edits,
        )


@functools.lru_cache(maxsize=32)
def get_canonicalizer(terms: tuple[str, ...]) -> PhoneticCanon:
    """Return a cached PhoneticCanon instance for the given vocabulary tuple."""
    return PhoneticCanon(terms)


def canonicalize_text(
    text: str, terms: Sequence[str]
) -> tuple[str, list[CanonicalEdit]]:
    """Canonicalize text against a glossary list and return (text, edits)."""
    if not text or not terms:
        return text, []
    return get_canonicalizer(tuple(terms)).canonicalize_with_edits(text)


def canonicalize_result(
    result: TranscriptionResult, terms: Sequence[str]
) -> tuple[TranscriptionResult, list[CanonicalEdit]]:
    """Canonicalize result.text and every segment.text against a glossary list."""
    if not terms:
        return result, []
    return get_canonicalizer(tuple(terms)).canonicalize_result(result)
