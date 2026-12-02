"""Offline keyboard composition and draft actions for the VR overlay."""

import gzip
import json
import logging
import sys
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from pathlib import Path
from time import monotonic
from typing import NamedTuple

from .user_lexicon import UserLexiconStore, is_chinese_phrase


_PAGE_SIZE = 9
_SENTENCE_BEAM_WIDTH = 3
_SEGMENT_COST = 12
_MAX_CORRECTION_LENGTH = 24
_MAX_DOUBLE_SUBSTITUTIONS = 384
_MAX_CORRECTED_SENTENCES = 12
_QWERTY_NEIGHBORS = dict(zip(
    "qwertyuiopasdfghjklzxcvbnm",
    ("wa", "qeas", "wrsd", "etdf", "ryfg", "tugh", "yihj", "uojk", "ipkl", "ol",
     "qwsz", "weadzx", "ersfxc", "rtdgcv", "tyfhvb", "yugjbn", "uihknm", "iojlm", "opk",
     "asx", "sdzc", "dfxv", "fgcb", "ghvn", "hjbm", "jkn"),
))
_FINAL_TYPOS = (("gn", "ng"), ("mg", "ng"), ("ue", "ve"), ("ve", "ue"),
                ("iu", "ui"), ("ui", "iu"), ("ei", "ie"), ("ie", "ei"),
                ("ao", "oa"), ("oa", "ao"))
_FUZZY_INITIALS = (("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l"), ("f", "h"))
_FUZZY_FINALS = (("an", "ang"), ("en", "eng"), ("in", "ing"))
# Common continuations whose combined corpus frequency is missing from the
# dictionary. Use them only when their own readings match the typed tail.
_COMMON_TAILS = {"今天": ("中午", "真"), "我想": ("看",)}
_LOG = logging.getLogger(__name__)
_PINYIN_DISPLAY = str.maketrans("vV", "üÜ")
_MODES = ("en", "zh", "ja")
_SHIFT_DOUBLE_TAP_SECONDS = 0.35
_SHIFTED = dict(zip("1234567890-=[]\\;',./\x60", "!@#$%^&*()_+{}|:\"<>?~"))
_SHIFTED["?"] = "/"
_PUNCTUATION = {
    "zh": dict(zip(",.?!;", "，。？！；")),
    "ja": dict(zip(",.?!;", "、。？！；")),
}


def key_symbol(mode, key, *, shifted=False):
    if shifted:
        key = _SHIFTED.get(key, key)
    return _PUNCTUATION.get(mode, {}).get(key, key)


@dataclass(frozen=True)
class IMEAction:
    commit_text: str = ""
    backspace_draft: int = 0
    clear_draft: bool = False
    confirm_draft: bool = False
    undo_draft: bool = False


class _Candidate(NamedTuple):
    text: str
    consumed: int
    reading: str = ""


@lru_cache(maxsize=2)
def _load_lexicon(mode):
    filename = {"zh": "zh_pinyin_lexicon.json.gz", "ja": "ja_kana_lexicon.json.gz"}[mode]
    paths = []
    if getattr(sys, "_MEIPASS", None):
        paths.append(Path(sys._MEIPASS) / "vr_overlay" / "data" / filename)
    paths.append(Path(__file__).resolve().parent / "data" / filename)
    path = next((path for path in paths if path.is_file()), paths[-1])
    data = json.loads(gzip.decompress(path.read_bytes()))
    return _PinyinLexicon(*data) if mode == "zh" else data


def _matching_keys(keys, prefix):
    start = bisect_left(keys, prefix)
    stop = bisect_left(keys, prefix + "{", lo=start)
    return keys[start:stop]


def _split_pinyin(raw):
    key_chars = []
    raw_ends = [0]
    breaks = 0
    for char in raw:
        if char == "'":
            breaks |= 1 << len(key_chars)
            raw_ends[-1] += 1
        else:
            key_chars.append("v" if char == "ü" else char)
            raw_ends.append(raw_ends[-1] + 1)
    return "".join(key_chars), raw_ends, breaks


class _PinyinLexicon:
    def __init__(self, words, costs, boundaries, single, full, initials):
        self.words = words
        self.costs = costs
        self.boundaries = boundaries
        self.single = single
        self.full = full
        self.initials = initials
        # The generator writes JSON dictionaries in sorted key order.
        self.single_keys = tuple(single)
        self.full_keys = tuple(full)
        self.initial_keys = tuple(initials)
        self.reading_prefixes = {
            reading[:end]
            for reading in chain(self.single_keys, self.full_keys)
            for end in range(1, len(reading) + 1)
        }
        self.max_syllable_length = max(map(len, self.single_keys))
        self.word_ids = sorted(range(len(words)), key=words.__getitem__)
        self.sorted_words = tuple(words[word] for word in self.word_ids)

    def predict_next(self, prefix, limit=12):
        start = bisect_left(self.sorted_words, prefix)
        ranked = []
        for index in range(start, len(self.sorted_words)):
            word = self.sorted_words[index]
            if not word.startswith(prefix):
                break
            suffix = word[len(prefix):]
            if is_chinese_phrase(suffix):
                ranked.append((self.costs[self.word_ids[index]], suffix))
        return list(dict.fromkeys(suffix for _, suffix in sorted(ranked)))[:limit]

    def _exact_paths(self, key, breaks):
        # Each edge covers one character reading or one complete phrase. An
        # apostrophe requires a syllable boundary at that input position.
        best = {0: {"": 0}}
        partial = []
        exact = []
        size = len(key)
        for start in range(size):
            if start not in best:
                continue
            breaks_at_start = breaks >> start
            for end in range(start + 1, size + 1):
                part = key[start:end]
                if part not in self.reading_prefixes:
                    break
                internal_breaks = breaks_at_start & ((1 << (end - start)) - 2)
                full_ids = self.full.get(part)
                if internal_breaks:
                    full_ids = [word for word in full_ids or ()
                                if self.boundaries[word] & internal_breaks == internal_breaks]
                single_ids = self.single.get(part) if not internal_breaks else None
                if single_ids and full_ids:
                    ids = sorted((*single_ids, *full_ids), key=self.costs.__getitem__)
                else:
                    ids = single_ids or full_ids
                    if not ids:
                        continue
                if start == 0:
                    if end == size:
                        exact = ids
                        continue
                    partial.append((end, ids))

                paths = best.setdefault(end, {})
                # Keep the generator's preferred common character for
                # single-character readings such as ma (吗) and a (啊).
                preferred_cost = self.costs[ids[0]]
                for rank, word_id in enumerate(ids[:_SENTENCE_BEAM_WIDTH]):
                    edge_cost = max(self.costs[word_id], preferred_cost + bool(rank)) + _SEGMENT_COST
                    for text, cost in best[start].items():
                        sentence = text + self.words[word_id]
                        new_cost = cost + edge_cost
                        if sentence not in paths or new_cost < paths[sentence]:
                            paths[sentence] = new_cost
                best[end] = dict(sorted(paths.items(), key=lambda path: path[1])[:_SENTENCE_BEAM_WIDTH])
        return best, partial, exact

    @lru_cache(maxsize=128)
    def _prefix_words(self, key, breaks, *, initials=False):
        # These ranked IDs come only from the immutable built-in dictionary.
        completions = set()
        prefix_breaks = breaks & ~1
        for mapping, keys in ((self.single, self.single_keys), (self.full, self.full_keys)):
            for reading in _matching_keys(keys, key):
                if reading != key:
                    ids = mapping[reading]
                    if prefix_breaks:
                        ids = [word for word in ids if self.boundaries[word] & prefix_breaks == prefix_breaks]
                    completions.update(ids)
        if initials and not breaks:
            for reading in _matching_keys(self.initial_keys, key):
                if reading != key:
                    completions.update(self.initials[reading])
        return tuple(sorted(sorted(completions), key=self.costs.__getitem__))

    @lru_cache(maxsize=128)
    def _prefix_candidates(self, key, breaks, raw_size):
        return tuple(_Candidate(self.words[word], raw_size)
                     for word in self._prefix_words(key, breaks, initials=True))

    def _tail_completions(self, key, breaks, best):
        ranked = {}
        # Only extend an incomplete syllable after a known prefix.
        for start in range(max(1, len(key) - self.max_syllable_length + 1), len(key)):
            tail = key[start:]
            if start not in best or tail in self.single or breaks >> (start + 1):
                continue
            if not _matching_keys(self.single_keys, tail):
                continue
            words = self._prefix_words(tail, 0)
            for prefix, cost in best[start].items():
                preferred = _COMMON_TAILS.get(prefix, ())
                shortlist = words[:12]
                if preferred:
                    shortlist += tuple(word for word in words[12:] if self.words[word] in preferred)
                for word in shortlist:
                    text = prefix + self.words[word]
                    score = self.words[word] not in preferred, cost + self.costs[word]
                    if text not in ranked or score < ranked[text]:
                        ranked[text] = score
        return sorted(ranked, key=ranked.__getitem__)[:24]

    def _correction_variants(self, raw, broken):
        variants = {}

        def add(reading, penalty):
            if reading != raw:
                variants.setdefault(reading, penalty)

        for index, char in enumerate(raw[:-1]):
            pair = raw[index:index + 2]
            if "'" in pair:
                continue
            before, after = raw[:index], raw[index + 2:]
            if pair[0] == pair[1]:
                add(before + char + after, 10)
            else:
                add(before + pair[::-1] + after, 12)
            for typo, final in _FINAL_TYPOS:
                if pair == typo:
                    add(before + final + after, 12)

        neighbors = [_QWERTY_NEIGHBORS.get(char, "") for char in raw]
        for index, choices in enumerate(neighbors):
            for replacement in choices:
                add(raw[:index] + replacement + raw[index + 1:], 16)

        for index in range(len(raw)):
            for pairs in (_FUZZY_INITIALS, _FUZZY_FINALS):
                for left, right in pairs:
                    for source, target in ((left, right), (right, left)):
                        if raw.startswith(source, index):
                            add(raw[:index] + target + raw[index + len(source):], 35)

        if len(raw) >= 4:
            choices = ((left, right) for left in broken for right in broken if left < right)
            attempts = 0
            for left, right in choices:
                for first in neighbors[left]:
                    for second in neighbors[right]:
                        add(raw[:left] + first + raw[left + 1:right] + second + raw[right + 1:], 32)
                        attempts += 1
                        if attempts == _MAX_DOUBLE_SUBSTITUTIONS:
                            return variants
        return variants

    def _can_segment(self, key, breaks):
        size = len(key)
        reachable = {0}
        for start in range(size):
            if start not in reachable:
                continue
            breaks_at_start = breaks >> start
            for end in range(start + 1, min(size, start + self.max_syllable_length) + 1):
                if (key[start:end] in self.single and
                        not breaks_at_start & ((1 << (end - start)) - 2)):
                    if end == size:
                        return True
                    reachable.add(end)
        return size == 0

    def _corrected(self, raw, key, raw_ends, breaks, best, *, allow_sentences):
        if not 2 <= len(raw) <= _MAX_CORRECTION_LENGTH:
            return ()
        # Anchor compound corrections near the gap between exact prefix and
        # suffix readings, allowing an edit on either edge of a broken syllable.
        front = max((end for end in best if end < len(key)), default=0)
        back = len(key)
        reachable = {back}
        for start in range(len(key) - 1, -1, -1):
            for end in range(start + 1, min(len(key), start + self.max_syllable_length) + 1):
                if (end in reachable and key[start:end] in self.single and
                        not (breaks >> start) & ((1 << (end - start)) - 2)):
                    reachable.add(start)
                    break
        back = min((start for start in reachable if start), default=back)
        broken = range(raw_ends[max(0, min(front, back) - 1)],
                       raw_ends[min(len(key), max(front, back) + 1)])
        variants = self._correction_variants(raw.replace("ü", "v"), broken)
        ranked = {}
        segmented = []
        for reading, penalty in variants.items():
            fixed, _, boundaries = _split_pinyin(reading) if breaks else (reading, None, 0)
            ids = (*self.single.get(fixed, ()), *self.full.get(fixed, ()))
            boundaries &= (1 << len(fixed)) - 2
            for word in ids:
                if self.boundaries[word] & boundaries == boundaries:
                    score = penalty, self.costs[word], reading
                    text = self.words[word]
                    ranked[text] = min(score, ranked.get(text, score))
            if not ids:
                segmented.append((penalty, fixed, boundaries, reading))
        if not ranked and allow_sentences:
            # Check syllable reachability before running the more expensive
            # sentence beam. Keep a fixed budget of viable repaired readings.
            attempts = 0
            for penalty, fixed, boundaries, reading in sorted(segmented):
                if not self._can_segment(fixed, boundaries):
                    continue
                paths, _, _ = self._exact_paths(fixed, boundaries)
                for text, cost in paths.get(len(fixed), {}).items():
                    score = penalty, cost, reading
                    ranked[text] = min(score, ranked.get(text, score))
                attempts += 1
                if attempts == _MAX_CORRECTED_SENTENCES:
                    break
        return tuple(_Candidate(text, len(raw), ranked[text][2])
                     for text in sorted(ranked, key=ranked.__getitem__)[:12])

    def candidates(self, raw, *, user_lexicon=None, pinyin_correction=True):
        key, raw_ends, breaks = _split_pinyin(raw)
        if not key:
            return ()
        size = len(key)
        raw_size = len(raw)
        best, partial, exact = self._exact_paths(key, breaks)

        user_matches = {"exact": [], "initials": [], "prefix": []}
        if user_lexicon is not None:
            for word, _, kind in user_lexicon.lookup(key, allow_initials=not breaks):
                user_matches[kind].append(_Candidate(word, raw_size))

        candidates = user_matches["exact"].copy()
        # A known whole reading should lead when splitting it makes for a
        # less probable interpretation, as with nihao and shibuya.
        whole_cost = self.costs[exact[0]] if exact else float("inf")
        candidates.extend(_Candidate(text, raw_size) for text, cost in best.get(size, {}).items()
                          if cost < whole_cost)
        candidates.extend(_Candidate(self.words[word], raw_size) for word in exact)
        candidates.extend(_Candidate(text, raw_size) for text, cost in best.get(size, {}).items()
                          if cost >= whole_cost)
        candidates.extend(user_matches["initials"])
        if not breaks:
            candidates.extend(_Candidate(self.words[word], raw_size)
                              for word in self.initials.get(key, ()))

        # A completion consumes all input, while a partial selection only
        # consumes the matching part of the buffer and its following apostrophe.
        partials = [_Candidate(self.words[word], raw_ends[end])
                    for end, ids in reversed(partial) for word in ids]
        completions = self._prefix_candidates(key, breaks, raw_size)
        had_full_candidate = bool(candidates)
        tails = self._tail_completions(key, breaks, best) if not exact else ()
        if not had_full_candidate:
            candidates.extend(user_matches["prefix"])
            candidates.extend(completions)
        elif partial and best.get(size):
            # Keep the longest exact partial near the sentence it came from.
            candidates.extend(partials[:1])
        if pinyin_correction and not (exact or user_matches["exact"]):
            candidates.extend(self._corrected(raw, key, raw_ends, breaks, best,
                                              allow_sentences=not tails))
        candidates.extend(_Candidate(text, raw_size) for text in tails)
        candidates.extend(partials)
        if had_full_candidate:
            candidates.extend(user_matches["prefix"])
            candidates.extend(completions)
        # The same surface can match both a short segment and a completion.
        # Keep its highest-ranked interpretation and the corresponding span.
        unique = {}
        for candidate in candidates:
            unique.setdefault(candidate.text, candidate)
        return tuple(unique.values())


def _romaji_table():
    vowels = "aiueo"
    rows = {
        "": "あいうえお", "k": "かきくけこ", "g": "がぎぐげご",
        "s": "さしすせそ", "z": "ざじずぜぞ", "t": "たちつてと",
        "n": "なにぬねの", "h": "はひふへほ", "b": "ばびぶべぼ",
        "p": "ぱぴぷぺぽ", "m": "まみむめも", "r": "らりるれろ",
        "d": "だぢづでど", "f": ("ふぁ", "ふぃ", "ふ", "ふぇ", "ふぉ"),
        "v": ("ゔぁ", "ゔぃ", "ゔ", "ゔぇ", "ゔぉ"),
    }
    table = {prefix + vowel: kana for prefix, row in rows.items()
             for vowel, kana in zip(vowels, row)}
    for prefixes, stem in (
        (("ky",), "き"), (("gy",), "ぎ"), (("sh", "sy"), "し"),
        (("j", "jy", "zy"), "じ"), (("ch", "ty", "cy"), "ち"),
        (("ny",), "に"), (("hy",), "ひ"), (("by",), "び"), (("py",), "ぴ"),
        (("my",), "み"), (("ry",), "り"), (("dy",), "ぢ"),
        (("fy",), "ふ"), (("vy",), "ゔ"),
    ):
        for prefix in prefixes:
            table.update({prefix + vowel: stem + kana for vowel, kana in zip("auo", "ゃゅょ")})
    for prefix in ("l", "x"):
        table.update({prefix + vowel: kana for vowel, kana in zip(vowels, "ぁぃぅぇぉ")})
        table.update({prefix + "y" + vowel: kana for vowel, kana in zip(vowels, "ゃぃゅぇょ")})
        table.update({prefix + suffix: kana for suffix, kana in
                      (("tsu", "っ"), ("tu", "っ"), ("wa", "ゎ"), ("ka", "ゕ"), ("ke", "ゖ"))})
    table.update({
        "ya": "や", "yu": "ゆ", "yo": "よ", "wa": "わ", "wo": "を",
        "shi": "し", "chi": "ち", "tsu": "つ", "ji": "じ", "ti": "てぃ", "di": "でぃ",
        "wi": "うぃ", "we": "うぇ", "ye": "いぇ", "who": "うぉ",
        "wha": "うぁ", "whi": "うぃ", "whe": "うぇ", "whu": "う",
        "tsa": "つぁ", "tsi": "つぃ", "tse": "つぇ", "tso": "つぉ",
        "she": "しぇ", "je": "じぇ", "che": "ちぇ",
        "sye": "しぇ", "zye": "じぇ", "tye": "ちぇ",
        "thi": "てぃ", "dhi": "でぃ", "thu": "てゅ", "dhu": "でゅ",
        "twa": "とぁ", "twi": "とぃ", "twu": "とぅ", "twe": "とぇ", "two": "とぉ",
        "dwa": "どぁ", "dwi": "どぃ", "dwu": "どぅ", "dwe": "どぇ", "dwo": "どぉ",
        "kwa": "くぁ", "kwi": "くぃ", "kwe": "くぇ", "kwo": "くぉ",
        "gwa": "ぐぁ", "gwi": "ぐぃ", "gwe": "ぐぇ", "gwo": "ぐぉ",
        "-": "ー",
    })
    return table


_ROMAJI = _romaji_table()
_KUNREI = {**_ROMAJI, "ti": "ち", "di": "ぢ"}
_LOANWORD_WO = {**_ROMAJI, "wo": "うぉ"}
_GEMINATE = "bcdfghjklmpqrstvwxyz"
_LONG_VOWELS = dict(zip("āīūēōâîûêô", ("aa", "ii", "uu", "ee", "ou") * 2))
_EXPAND_VOWELS = str.maketrans(_LONG_VOWELS)


def _to_katakana(text):
    return "".join(chr(ord(char) + 0x60) if "ぁ" <= char <= "ゖ" else char for char in text)


def _to_hiragana(text):
    return "".join(chr(ord(char) - 0x60) if "ァ" <= char <= "ヶ" else char for char in text)


def _convert_romaji(raw, table=_ROMAJI, flush_n=False):
    raw = raw.translate(_EXPAND_VOWELS)
    kana = []
    i = 0
    while i < len(raw):
        char = raw[i]
        following = raw[i + 1:i + 2]
        if char == "n":
            if following == "'":
                kana.append("ん")
                i += 2
                continue
            if following == "n":
                # The second n begins na/nya when a vowel or y follows it.
                third = raw[i + 2:i + 3]
                kana.append("ん")
                i += 1 if third and third in "aiueoy" else 2
                continue
            if (following and following not in "aiueoy") or (not following and flush_n):
                kana.append("ん")
                i += 1
                continue
        if (char == following and char in _GEMINATE) or (
                char == "t" and raw.startswith("ch", i + 1)):
            kana.append("っ")
            i += 1
            continue

        for width in range(min(4, len(raw) - i), 0, -1):
            match = table.get(raw[i:i + width])
            if match:
                kana.append(match)
                i += width
                break
        else:
            kana.append(char)
            i += 1
    return "".join(kana)


class TrilingualIME:
    """Stateful compose buffer. Switching mode or symbol page clears composition."""

    def __init__(self, mode: str = "en", user_lexicon: UserLexiconStore | None = None,
                 *, use_user_lexicon: bool = True, pinyin_correction: bool = True) -> None:
        self.mode = "en"
        self.symbol_page = False
        self.shift = False
        self.caps = False
        self.ja_katakana = False
        self._last_shift = None
        self._user_lexicon = user_lexicon
        self._use_user_lexicon = use_user_lexicon
        self._lexicon_revision = None
        self._last_committed_word = ""
        self._predictions: tuple[_Candidate, ...] = ()
        self._pinyin_correction = bool(pinyin_correction)
        self.clear_composing()
        self.set_mode(mode)

    @property
    def composing_display(self) -> str:
        if self.mode == "ja":
            display, *_ = self._japanese_readings()
            return _to_katakana(display) if self.ja_katakana else display
        return self._buffer.translate(_PINYIN_DISPLAY) if self.mode == "zh" else self._buffer

    @property
    def candidates(self) -> tuple[str, ...]:
        return tuple(candidate.text for candidate in self._candidates())

    @property
    def all_candidates(self) -> tuple[str, ...]:
        return self.candidates

    @property
    def candidates_page(self) -> list[str]:
        candidates = self._candidates()
        first = self.page_index * _PAGE_SIZE
        return [candidate.text for candidate in candidates[first:first + _PAGE_SIZE]]

    @property
    def total_candidates(self) -> int:
        return len(self._candidates())

    @property
    def page_count(self) -> int:
        return (self.total_candidates + _PAGE_SIZE - 1) // _PAGE_SIZE

    @property
    def page_index(self) -> int:
        return self._page_index

    def next_page(self) -> None:
        self._page_index = min(self._page_index + 1, max(0, self.page_count - 1))

    def prev_page(self) -> None:
        self._page_index = max(0, self._page_index - 1)

    @property
    def pinyin_correction(self) -> bool:
        return self._pinyin_correction

    def set_pinyin_correction(self, enabled: bool) -> None:
        if self._pinyin_correction != bool(enabled):
            self._pinyin_correction = bool(enabled)
            self._cached_candidates = None
            self._page_index = 0

    @property
    def is_predicting(self) -> bool:
        return bool(not self._buffer and self._predictions)

    def clear_predictions(self) -> None:
        if self._predictions:
            self._predictions = ()
            self._page_index = 0

    def _replace_composing(self, raw):
        self.clear_predictions()
        self._buffer = raw
        self._page_index = 0
        self._cached_candidates = None

    def clear_composing(self) -> None:
        self._composed_parts = []
        self._replace_composing("")

    clear_composition = clear_composing

    def set_mode(self, mode: str) -> None:
        if mode not in _MODES:
            raise ValueError(f"Unsupported IME mode: {mode}")
        if mode != self.mode:
            self.clear_composing()
            self._last_committed_word = ""
            self.mode = mode
            self.symbol_page = False
            self.shift = False
            self._last_shift = None

    def cycle_mode(self) -> None:
        self.set_mode(_MODES[(_MODES.index(self.mode) + 1) % len(_MODES)])

    def toggle_symbols(self) -> None:
        self.clear_composing()
        self.symbol_page = not self.symbol_page
        self._last_shift = None

    def toggle_shift(self) -> None:
        now = monotonic()
        if self.caps:
            self.caps = False
            self.shift = False
        elif self.shift and self._last_shift is not None and now - self._last_shift <= _SHIFT_DOUBLE_TAP_SECONDS:
            self.caps = True
            self.shift = False
        else:
            self.shift = not self.shift
        self._last_shift = now if self.shift else None

    def toggle_ja_kana(self) -> None:
        self.ja_katakana = not self.ja_katakana
        if self.mode == "ja":
            self._replace_composing(self._buffer)

    def _japanese_readings(self, flush_n=False):
        raw = _to_hiragana(self._buffer.lower())
        readings = [_convert_romaji(raw, flush_n=flush_n)]
        if "ti" in raw or "di" in raw:
            readings.append(_convert_romaji(raw, _KUNREI, flush_n))
        if "wo" in raw:
            readings.append(_convert_romaji(raw, _LOANWORD_WO, flush_n))
        readings = list(dict.fromkeys(readings))
        # Resolve ambiguous whole words using their dictionary readings. Keep
        # the default spelling first when a single syllable is being entered.
        if len(readings) > 1 and len(raw) > 2:
            lexicon = _load_lexicon("ja")
            readings.sort(key=lambda reading: reading not in lexicon)
        return readings

    def _japanese_candidates(self):
        hiragana, *alternatives = self._japanese_readings(flush_n=True)
        lexicon = _load_lexicon("ja")
        katakana = _to_katakana(hiragana)
        preferred = [katakana] if self.ja_katakana else []
        converted = lexicon.get(hiragana, ())
        preferred.extend(converted[:5])
        preferred.extend((hiragana, katakana))
        preferred.extend(converted[5:])
        for alternative in alternatives:
            preferred.extend((alternative, _to_katakana(alternative)))
            preferred.extend(lexicon.get(alternative, ()))
        return tuple(_Candidate(text, len(self._buffer)) for text in dict.fromkeys(preferred))

    def _get_user_lexicon(self):
        if self._use_user_lexicon:
            if self._user_lexicon is None:
                self._user_lexicon = UserLexiconStore()
            return self._user_lexicon

    def _candidates(self):
        if self.mode == "zh" and self.is_predicting:
            return self._predictions
        user_lexicon = self._get_user_lexicon() if self._buffer and self.mode == "zh" else None
        revision = user_lexicon.maybe_reload() if user_lexicon is not None else None
        if revision != self._lexicon_revision:
            self._cached_candidates = None
            self._lexicon_revision = revision
        if self._cached_candidates is None:
            if not self._buffer:
                self._cached_candidates = ()
            elif self.mode == "zh":
                self._cached_candidates = _load_lexicon("zh").candidates(
                    self._buffer.lower(), user_lexicon=user_lexicon,
                    pinyin_correction=self.pinyin_correction)
            else:
                self._cached_candidates = self._japanese_candidates()
            self._page_index = min(self._page_index, max(0, (len(self._cached_candidates) - 1) // _PAGE_SIZE))
        return self._cached_candidates

    def select_candidate(self, index_in_page: int) -> IMEAction:
        if not 0 <= index_in_page < _PAGE_SIZE:
            return IMEAction()
        candidates = self._candidates()
        index = self.page_index * _PAGE_SIZE + index_in_page
        if index < len(candidates):
            return IMEAction(commit_text=self._select(candidates[index]))
        return IMEAction()

    def select_candidate_index(self, global_index: int, *, expected_text: str | None = None) -> IMEAction:
        candidates = self._candidates()
        if 0 <= global_index < len(candidates):
            candidate = candidates[global_index]
            if expected_text is None or candidate.text == expected_text:
                return IMEAction(commit_text=self._select(candidate))
        return IMEAction()

    def _select(self, candidate):
        reading = candidate.reading or self._buffer[:candidate.consumed]
        remainder = self._buffer[candidate.consumed:]
        store = self._get_user_lexicon() if self.mode == "zh" else None
        if store is not None and reading:
            self._composed_parts.append((candidate.text, reading))
            try:
                store.record_usage(candidate.text, reading)
                if not remainder and len(self._composed_parts) >= 2:
                    words, readings = zip(*self._composed_parts)
                    phrase = "".join(words)
                    if 2 <= len(phrase) <= 8 and is_chinese_phrase(phrase):
                        store.record_usage(phrase, "".join(readings))
            except (OSError, ValueError, TypeError) as error:
                _LOG.debug("Could not save VR keyboard learning: %s", type(error).__name__)
        chinese = self.mode == "zh" and is_chinese_phrase(candidate.text)
        if chinese:
            if store is not None and self._last_committed_word:
                try:
                    store.record_bigram(self._last_committed_word, candidate.text)
                except (OSError, ValueError, TypeError) as error:
                    _LOG.debug("Could not save VR keyboard association: %s", type(error).__name__)
            self._last_committed_word = candidate.text
        if remainder:
            self._replace_composing(remainder)
        else:
            self.clear_composing()
            if chinese:
                learned = []
                if store is not None:
                    try:
                        learned = store.predict_next(candidate.text, limit=12)
                    except (OSError, ValueError, TypeError) as error:
                        _LOG.debug("Could not load VR keyboard associations: %s", type(error).__name__)
                built_in = _load_lexicon("zh").predict_next(candidate.text)
                predictions = tuple(dict.fromkeys((*learned, *built_in)))[:12]
                self._predictions = tuple(_Candidate(word, 0) for word in predictions)
        return candidate.text

    def _commit_composing(self):
        if not self._buffer:
            self.clear_predictions()
            return ""
        candidates = self._candidates()
        if candidates:
            candidate = candidates[0]
            if candidate.consumed == len(self._buffer):
                return self._select(candidate)
        display = self.composing_display
        self.clear_composing()
        return display

    def input_key(self, key: str) -> IMEAction:
        """Accept printable keys, Space, Backspace, Enter/Confirm, Clear and Undo."""
        if not key:
            return IMEAction()
        name = key.lower()
        if name == "shift":
            self.toggle_shift()
            return IMEAction()

        self._last_shift = None
        if name in ("backspace", "\b", "\x7f"):
            self.clear_predictions()
            if len(self._buffer) > 1:
                self._replace_composing(self._buffer[:-1])
                return IMEAction()
            if self._buffer:
                self.clear_composing()
                return IMEAction()
            self._composed_parts.clear()
            return IMEAction(backspace_draft=1)
        if name == "clear":
            self.clear_composing()
            self._last_committed_word = ""
            return IMEAction(clear_draft=True)
        if name == "undo":
            self._composed_parts.clear()
            self.clear_predictions()
            self._last_committed_word = ""
            return IMEAction(undo_draft=True)
        if name in ("enter", "\r", "\n"):
            self.clear_predictions()
            if self.mode in ("zh", "ja") and self._buffer:
                raw = self._buffer
                self.clear_composing()
                return IMEAction(commit_text=raw)
            return IMEAction()
        if name == "confirm":
            text = self._commit_composing()
            self.clear_predictions()
            return IMEAction(commit_text=text, confirm_draft=True)
        if name in ("space", " "):
            if self._buffer:
                # Space always chooses candidate zero, even from a later page.
                self._page_index = 0
                if self.total_candidates:
                    return self.select_candidate(0)
                return IMEAction(commit_text=self._commit_composing())
            self.clear_predictions()
            return IMEAction(commit_text=" ")
        if len(key) != 1 or not key.isprintable():
            return IMEAction()

        is_letter = len(name) == 1 and "a" <= name <= "z"
        if not self.symbol_page:
            if self.shift and not key.isalpha():
                self.shift = False
                return IMEAction(commit_text=self._commit_composing() + key_symbol(self.mode, key, shifted=True))
            if name in "0123456789-=" and self._buffer and self.mode in ("zh", "ja"):
                if name.isdigit():
                    return self.select_candidate(int(name) - 1)
                if self.page_count > 1:
                    (self.prev_page if name == "-" else self.next_page)()
                    return IMEAction()
            if is_letter and self.mode in ("zh", "ja"):
                letter = name.upper() if key.isupper() or self.shift != self.caps else name
                self.shift = False
                self._replace_composing(self._buffer + letter)
                return IMEAction()
            if self.mode == "zh" and name in ("'", "ü"):
                self._replace_composing(self._buffer + key)
                return IMEAction()
            if self.mode == "ja" and (name in ("'", "ー") or
                                      name in _LONG_VOWELS or "ぁ" <= key <= "ゖ" or
                                      "ァ" <= key <= "ヶ"):
                self._replace_composing(self._buffer + key)
                return IMEAction()

        if self.mode == "en" and is_letter and not self.symbol_page:
            key = name.upper() if self.shift != self.caps else name
            self.shift = False
        return IMEAction(commit_text=self._commit_composing() + key_symbol(self.mode, key))
