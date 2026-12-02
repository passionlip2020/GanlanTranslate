# Adapted from AI-VRC-translator (app/correction.py, app/glossary_fix.py, eval/trigger.py).
# MIT License
#
# Copyright (c) 2026 VRChat Translator contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Local parsing and routing for self-translation corrections."""

from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import re
import unicodedata
from typing import NamedTuple


CONTINUATION_SECONDS = 15
MODES = ('off', 'rules', 'rules_llm')
_COMMAND_CHARS = str.maketrans(
    '識別糾證錯換為應該刪除將後邊補說講寫個兩邊讀稱處處標點這從讓對義變聲組詞嗎請幫樣樣離準裡裏複',
    '识别纠证错换为应该删除将后边补说讲写个两边读称处处标点这从让对义变声组词吗请帮样样离准里里复',
)
_EDGE = ' \t\r\n，,。.!！?？:：;；、…'
_QUOTES = '"“”「」『』‘’'
_CJK = re.compile(r'[\u3400-\u9fff]+')
_TRIGGER = '修正识别'
_ALIASES = ('纠正识别', '修证识别', '修整识别', '修改识别', '休整识别',
            '休正识别', '修正指令', '修正指示', '识别修正', '识别纠正', '修正', '纠错')
_FILLER = re.compile(r'^(?:那个|就是|然后|[嗯呃哦啊])[\s，,。:：]+')
_EDIT_CLUE = re.compile(
    r'改成|改为|换成|换为|替换|删(?:掉|除|去)?|去掉|拿掉|'
    r'加(?:上|个)|插入|补(?:上|充)|不(?:是|对)|错了|应该是|应为|'
    r'拼(?:成|写|音)|读音|是.+的.+|偏旁|部首|[上下左右](?:边|面)|字[旁头底]|'
    r'更正|纠正|修改|修正|改一下|换一下|写错|写作|重说|重来|整句|上一句|前一句|'
    r'\b(?:replace|delete|insert|spell|spelled|spelling|instead)\b',
    re.IGNORECASE,
)
_REPEAT = re.compile(r'^(?:(?:我)?(?:再说一遍|重新说|重说(?:一遍)?|重来)|整句(?:改成|替换为|是))[\s，,。:：]*')
_SWAP = r'改成|改为|换成|换为|替换成|替换为|修正为|纠正为|纠正成|应该是|应为|应改[成为]'
_DELETE = r'删掉|删除|去掉|删去|拿掉'
_ADD = r'加上|添加|补上|补充|加一个|插入|加'
_PATTERNS = (
    ('replace', rf'^(?:(?:请|帮我)\s*)?(?:把|将)?\s*(?P<a>.+?)\s*(?:{_SWAP})\s*(?P<b>.+)$'),
    ('replace', r'^(?:不是(?P<a>.+?)|(?P<c>.+?)(?:不对|写错了|听错了|错了))[,，、\s]*(?:而)?(?:应该)?是\s*(?P<b>.+)$'),
    ('replace', r'^是(?P<b>.+?)[,，、\s]*(?:而)?不是(?P<a>.+)$'),
    ('delete', rf'^(?:(?:请|帮我)\s*)?(?:{_DELETE})\s*(?P<a>.+)$'),
    ('delete', rf'^(?:把|将)?\s*(?P<a>.+?)\s*(?:{_DELETE})$'),
    ('insert_after', rf'^在?\s*(?P<a>.+?)\s*(?:后面|后边|之后|后)\s*(?:{_ADD})\s*(?P<b>.+)$'),
    ('insert_before', rf'^在?\s*(?P<a>.+?)\s*(?:前面|前边|之前|前)\s*(?:{_ADD})\s*(?P<b>.+)$'),
    ('replace', r'^(?:把|将)?\s*(?P<a>[A-Za-z][\w’\'-]*)\s*(?:的)?(?:拼写(?:是|为)?|拼成|拼作|写成|spelled|is spelled)[\s:：]*(?P<b>.+)$'),
)
_PATTERNS = tuple((kind, re.compile(pattern, re.IGNORECASE)) for kind, pattern in _PATTERNS)
_INCOMPLETE = re.compile(
    rf'^(?:(?:请|帮我)\s*)?(?:[把将].*|不是.+|(?:{_DELETE})|在.+(?:之前|之后|前面|后面))$'
    rf'|(?:{_SWAP}|{_ADD}|应该是|而是|不是|拼成|拼写)$',
)
_STEP_SPLIT = re.compile(r'然后|接着|[；;]|[,，、](?=\s*(?:再?[把将在]|删掉|删除|去掉|拿掉|不是))')
_QUOTED = re.compile(r'"[^"]*"|“[^”]*”|「[^」]*」|『[^』]*』')
_IMPERATIVE = re.compile(r'^(?:(?:请|帮我)\s*)?(?:把|将|不是|删掉|删除|去掉|拿掉|在)')
_ENG_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")
_LETTERS = re.compile(r'[A-Za-z](?:[\s\-.,，、。·/]+[A-Za-z])+')


class Edit(NamedTuple):
    action: str
    target: str
    replacement: str = ''
    spelled: bool = False


@dataclass(frozen=True)
class Resolution:
    status: str
    text: str = ''
    message: str = ''


@dataclass(frozen=True)
class Trigger:
    instruction: str
    strict: bool


def _command(text):
    return text.translate(_COMMAND_CHARS)


def _key(text):
    return ''.join(
        _command(unicodedata.normalize('NFKC', char)).casefold()
        for char in text if char.isalnum()
    )


@lru_cache(maxsize=2048)
def _pinyin(text):
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return ()
    syllables = tuple(lazy_pinyin(text))
    return syllables if len(syllables) == len(text) else ()


_INITIALS = (('zh', 'z'), ('ch', 'c'), ('sh', 's'), ('n', 'l'), ('r', 'l'))
_FINALS = (('iang', 'ian'), ('uang', 'uan'), ('ing', 'in'), ('eng', 'en'), ('ang', 'an'))


def _fuzzy_syllable(syllable):
    for original, adjusted in _INITIALS:
        if syllable.startswith(original):
            syllable = adjusted + syllable[len(original):]
            break
    for original, adjusted in _FINALS:
        if syllable.endswith(original):
            return syllable[:-len(original)] + adjusted
    return syllable


def _sounds(text):
    return tuple(map(_fuzzy_syllable, _pinyin(text)))


def _trigger_head(text):
    text = text.lstrip(_EDGE + _QUOTES)
    for _ in range(2):
        filler = _FILLER.match(_command(text))
        if filler is None:
            break
        text = text[filler.end():]
    return text


def _plausible_trigger(head):
    if len(head) != 4 or not _CJK.fullmatch(head):
        return False
    for reference in (_TRIGGER, '识别修正'):
        matching = sum(a == b for a, b in zip(head, reference))
        if matching == 3:
            return True
        if matching >= 2:
            sounds = _sounds(head)
            if sounds and sounds == _sounds(reference):
                return True
    return False


def match_trigger(text, current='', *, partial=False):
    """Return the original command suffix, retaining its whitespace and punctuation."""
    raw = _trigger_head(text)
    indices = [i for i, char in enumerate(raw[:16]) if char not in _EDGE]
    head = _command(''.join(raw[i] for i in indices[:4]))
    if partial and head and any(trigger.startswith(head) for trigger in (_TRIGGER, *_ALIASES)):
        if len(indices) <= len(head):
            return Trigger('', head == _TRIGGER)
    if head.startswith(_TRIGGER):
        return Trigger(raw[indices[3] + 1:].lstrip(_EDGE), True)
    candidates = [alias for alias in _ALIASES if head.startswith(alias)]
    if (current or partial) and not any(len(alias) == 4 for alias in candidates) and _plausible_trigger(head):
        candidates.insert(0, head)
    for alias in candidates:
        suffix = raw[indices[len(alias) - 1] + 1:]
        instruction = suffix.lstrip(_EDGE)
        normalized = _command(instruction)
        if partial and not normalized:
            return Trigger('', False)
        if current and normalized and not normalized.startswith(('的', '很', '不重要')):
            if partial and len(alias) == 4 and _INCOMPLETE.search(normalized):
                return Trigger(instruction, False)
            if _IMPERATIVE.match(normalized) and _EDIT_CLUE.search(normalized):
                return Trigger(instruction, False)
            if suffix[:1] in '，,：:。' and _REPEAT.match(normalized):
                return Trigger(instruction, False)
            if _EDIT_CLUE.search(normalized) or _SHAPE.search(normalized):
                edit = _parse_edit(instruction.rstrip(_EDGE))
                if edit and (not edit.target or _locate(current, edit.target) is not None):
                    return Trigger(instruction, False)
                if suffix[:1] in '，,：:。' and any(
                    len(word) >= 2 and word in normalized for word in _anchors(current)
                ):
                    return Trigger(instruction, False)
            if suffix[:1] in '，,：:。' and _key(instruction) == _key(current):
                return Trigger(instruction, False)
    return None


def _anchors(text):
    words = re.findall(r'[\u3400-\u9fff]+|[a-zA-Z][a-zA-Z0-9]+', _command(text))
    for word in words:
        yield word
        if _CJK.fullmatch(word):
            for start in range(len(word) - 1):
                yield word[start:start + 2]


def _field(raw, match, name, *, last=False):
    start, end = match.span(name)
    if start < 0:
        return ''
    value = raw[start:end].strip()
    if last:
        value = value.rstrip(_EDGE)
    return value.strip(_QUOTES).strip()


def _letters(text):
    value = unicodedata.normalize('NFKC', text).strip()
    if _LETTERS.fullmatch(value):
        return ''.join(char for char in value if char.isascii() and char.isalpha())
    return ''


def _case_like(word, letters):
    if word.isupper():
        return letters.upper()
    if word.istitle():
        return letters.capitalize()
    return letters.lower()


def _parse_edit(raw):
    raw = re.sub(r'^(?:先|再)(?=\s*(?:把|[将將]|在|删|刪|去掉))\s*', '', raw)
    command = _command(raw)
    shape = _shape_edit(raw, command)
    if shape is not None:
        return shape
    if _COMPONENT_HINT.search(command):
        return None
    for action, pattern in _PATTERNS:
        hit = pattern.fullmatch(command)
        if hit is None:
            continue
        target = _field(raw, hit, 'a') or _field(raw, hit, 'c')
        replacement = _field(raw, hit, 'b', last=True) if action != 'delete' else ''
        if not target or (action != 'delete' and not replacement):
            return None
        letters = _letters(replacement)
        return Edit(action, target, letters or replacement, bool(letters))
    letters = _letters(raw.rstrip(_EDGE))
    return Edit('spell', '', letters, True) if letters else None


def _locate(text, target, *, exact=False):
    spans = [(match.start(1), match.end(1)) for match in _literal_matches(text, target, exact=exact)]
    if spans:
        return spans[0] if len(spans) == 1 else None
    if exact:
        return None

    normalized = _key(target)
    if not normalized:
        return None
    indices = [i for i, char in enumerate(text) if char.isalnum()]
    candidates = []
    if not _CJK.fullmatch(normalized):
        words = [(match.start(), match.end()) for match in _ENG_WORD.finditer(text)]
        spans = [(start, end) for start, end in words if _key(text[start:end]) == normalized]
        return spans[0] if len(spans) == 1 else None
    # Candidate offsets refer to the original text, retaining punctuation and spaces.
    width = len(normalized)
    target_sounds = _sounds(normalized)
    for offset in range(len(indices) - width + 1):
        start, end = indices[offset], indices[offset + width - 1] + 1
        candidate = _key(text[start:end])
        if not _CJK.fullmatch(candidate):
            continue
        if candidate == normalized:
            score = 1.1
        else:
            sounds = _sounds(candidate)
            if sounds and sounds == target_sounds:
                score = 1.0
            elif width >= 4 and sounds and target_sounds:
                score = min(
                    SequenceMatcher(None, sounds, target_sounds, autojunk=False).ratio(),
                    sum(a == b for a, b in zip(sounds, target_sounds)) / width,
                )
            else:
                continue
        if score >= 0.8:
            candidates.append((score, start, end))
    candidates.sort(reverse=True)
    if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.15):
        return candidates[0][1:]
    return None


def _literal_matches(text, target, *, exact=False):
    pattern = re.escape(target)
    if _ENG_WORD.fullmatch(target):
        pattern = r"(?<![A-Za-z0-9_'’\-])" + pattern + r"(?![A-Za-z0-9_'’\-])"
    return re.finditer(f'(?=({pattern}))', text, 0 if exact else re.IGNORECASE)


def _apply(text, edits, *, exact=False):
    current = text
    for action, target, replacement, spelled in edits:
        if action == 'repeat':
            current = replacement
            continue
        if action == 'spell':
            matches = [
                (SequenceMatcher(None, match[0].casefold(), replacement.casefold()).ratio(), match.span())
                for match in _ENG_WORD.finditer(current)
            ]
            matches.sort(reverse=True)
            span = matches[0][1] if matches and matches[0][0] >= 0.72 and (
                len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.15
            ) else None
        else:
            span = _locate(current, target, exact=exact)
        if span is None:
            return Resolution('failed', message='target')
        start, end = span
        old = current[start:end]
        if spelled:
            replacement = _case_like(old, replacement)
        if action == 'insert_after':
            start = end
            if old[-1:].isascii() and old[-1:].isalnum() and replacement[:1].isascii() and replacement[:1].isalnum():
                replacement = ' ' + replacement
        elif action == 'insert_before':
            end = start
            if old[:1].isascii() and old[:1].isalnum() and replacement[-1:].isascii() and replacement[-1:].isalnum():
                replacement += ' '
        elif action == 'replace' and not exact and old != target and replacement.isalnum():
            letters = iter(replacement)
            if sum(char.isalnum() for char in old) == len(replacement):
                replacement = ''.join(next(letters) if char.isalnum() else char for char in old)
        current = current[:start] + replacement + current[end:]
    if not current.strip(_EDGE + _QUOTES) or re.sub(r'\s+', '', current) == re.sub(r'\s+', '', text):
        return Resolution('failed', message='no_change')
    return Resolution('applied', current)


def resolve_rules(text, instruction, *, allow_repeat=True):
    raw = instruction.strip()
    command = _command(raw)
    if not raw.strip(_EDGE):
        return Resolution('waiting', message='continue')
    repeat = _REPEAT.match(command)
    if repeat:
        replacement = raw[repeat.end():]
        return _apply(text, [Edit('repeat', '', replacement)]) if replacement else Resolution(
            'waiting', message='continue',
        )

    quotes = [match.span() for match in _QUOTED.finditer(command)]
    separators = []
    segment_start = 0
    for match in _STEP_SPLIT.finditer(command):
        if any(start < match.start() < end for start, end in quotes):
            continue
        if (
            match[0] in ',，、' and command[match.end():].lstrip().startswith('不是')
            and command[segment_start:match.start()].lstrip(_EDGE).startswith('是')
        ):
            continue
        separators.append(match)
        segment_start = match.end()
    if separators:
        bounds = [0, *(item.end() for item in separators)]
        ends = [*(item.start() for item in separators), len(raw)]
        segments = [raw[start:end].strip(_EDGE).removeprefix('再').lstrip() for start, end in zip(bounds, ends)]
        edits = [_parse_edit(segment) for segment in segments]
        if all(edits):
            return _apply(text, edits)
        if any(edits) or any(_EDIT_CLUE.search(_command(segment)) for segment in segments):
            if not segments[-1] or _INCOMPLETE.search(_command(segments[-1])):
                return Resolution('waiting', message='continue')
            return Resolution('failed', message='unclear')

    edit = _parse_edit(raw.rstrip(_EDGE))
    if edit:
        return _apply(text, [edit])
    if _SHAPE.search(command):
        subject = _SHAPE_SUBJECT.fullmatch(command)
        if subject:
            word, character = (_field(raw, subject, name) for name in ('word', 'character'))
            if _locate(text, word) is None or (
                character and word.count(character) != (2 if subject['both'] else 1)
            ):
                return Resolution('failed', message='target')
    if _INCOMPLETE.search(command.rstrip(_EDGE)):
        return Resolution('waiting', message='continue')
    if _EDIT_CLUE.search(command) or _SHAPE.search(command):
        return Resolution('unmatched', message='unclear')
    if allow_repeat:
        return _apply(text, [Edit('repeat', '', raw)])
    return Resolution('failed', message='unclear')


def apply_llm_edit(text, response, instruction):
    if not isinstance(response, dict) or set(response) != {'action', 'target', 'replacement', 'reason'}:
        return Resolution('failed', message='invalid_response')
    if any(type(value) is not str or len(value) > 512 for value in response.values()):
        return Resolution('failed', message='invalid_response')
    action, target, replacement = (response[key] for key in ('action', 'target', 'replacement'))
    if action == 'unclear':
        return Resolution('failed', message='unclear')
    instruction_key = _key(instruction)
    target_key = _key(target)
    replacement_key = _key(replacement)
    if (
        action not in ('replace', 'delete', 'insert_before', 'insert_after')
        or not target.strip() or target != target.strip()
        or not target_key or target_key not in instruction_key or target_key == _key(text)
        or (action == 'delete' and replacement != '')
        or (action != 'delete' and not replacement.strip())
        or any(unicodedata.category(char).startswith('C') for char in target + replacement)
    ):
        return Resolution('failed', message='invalid_response')
    if replacement and (replacement_key or replacement.strip()) not in (
        instruction_key if replacement_key else instruction
    ):
        is_shape_edit = (
            action == 'replace' and _COMPONENT_HINT.search(_command(instruction))
            and _CJK.fullmatch(target) and _CJK.fullmatch(replacement)
            and len(target) == len(replacement)
            and sum(old != new for old, new in zip(target, replacement)) == 1
        )
        if not is_shape_edit:
            return Resolution('failed', message='invalid_response')
    return _apply(text, [Edit(action, target, replacement)], exact=True)


def diff_tokens(old, new):
    result = []
    for tag, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag in ('delete', 'replace'):
            result.append({'op': 'delete', 'text': old[a:b]})
        if tag in ('insert', 'replace'):
            result.append({'op': 'insert', 'text': new[c:d]})
        if tag == 'equal':
            result.append({'op': 'equal', 'text': new[c:d]})
    return result


def glossary_fix(text, *, draft='', terms=()):
    """Reconcile complete Chinese terms against unique, non-overlapping sound matches."""
    terms = {term for term in terms if len(term) >= 2 and _CJK.fullmatch(term)}
    if not terms or not text:
        return text, []
    lexicon = {}
    for term in sorted(terms):
        sounds = _sounds(term)
        if sounds:
            lexicon.setdefault(len(term), {}).setdefault(sounds, []).append(term)

    aligned = {}
    if draft and draft != text:
        for _, d1, d2, f1, f2 in SequenceMatcher(None, draft, text, autojunk=False).get_opcodes():
            if d2 - d1 == f2 - f1:
                aligned.update((f1 + offset, d1 + offset) for offset in range(f2 - f1))

    matches = []
    for run in _CJK.finditer(text):
        for width, vocabulary in lexicon.items():
            for start in range(run.start(), run.end() - width + 1):
                end = start + width
                old = text[start:end]
                candidates = vocabulary.get(_sounds(old), ())
                if candidates:
                    matches.append((start, end, old, candidates))

    fixes = []
    for start, end, old, candidates in matches:
        if len(candidates) != 1 or old in terms:
            continue
        term = candidates[0]
        if any(a < end and b > start and (a, b) != (start, end) for a, b, *_ in matches):
            continue
        locations = [(a, b) for a, b, _, words in matches if term in words]
        if len(locations) > 1:
            # A draft can disambiguate repeated sound matches only with a unique,
            # position-aligned occurrence of the exact glossary spelling.
            def supported(a, b):
                pos = aligned.get(a)
                return (
                    pos is not None
                    and draft[pos:pos + (b - a)] == term
                    and all(aligned.get(i) == pos + i - a for i in range(a, b))
                )

            if [location for location in locations if supported(*location)] != [(start, end)]:
                continue
        fixes.append((start, end, old, term))

    for start, end, old, term in sorted(fixes, reverse=True):
        text = text[:start] + term + text[end:]
    return text, [(old, term) for _, _, old, term in sorted(fixes)]


# A small table of unambiguous component pairs from the upstream rule engine.
_COMPONENTS = {
    ('钅', '令'): '铃', ('钅', '容'): '镕', ('钅', '中'): '钟', ('钅', '玉'): '钰',
    ('金', '令'): '鈴', ('金', '容'): '鎔', ('金', '中'): '鈡', ('金', '玉'): '鈺',
    ('艹', '止'): '芷', ('艹', '化'): '花', ('艹', '早'): '草', ('艹', '明'): '萌',
    ('氵', '青'): '清', ('氵', '羊'): '洋', ('氵', '可'): '河', ('氵', '每'): '海',
    ('氵', '工'): '江', ('氵', '去'): '法', ('氵', '告'): '浩',
    ('扌', '丁'): '打', ('扌', '召'): '招', ('扌', '立'): '拉',
    ('讠', '吾'): '语', ('讠', '青'): '请', ('讠', '成'): '诚', ('讠', '射'): '谢',
    ('言', '吾'): '語', ('言', '青'): '請', ('言', '成'): '誠', ('言', '射'): '謝',
    ('亻', '也'): '他', ('亻', '十'): '什', ('亻', '尔'): '你', ('亻', '木'): '休',
    ('女', '马'): '妈', ('女', '馬'): '媽', ('女', '子'): '好', ('女', '亭'): '婷',
    ('口', '马'): '吗', ('口', '馬'): '嗎', ('口', '天'): '吴', ('口', '巴'): '吧',
    ('木', '交'): '校', ('木', '目'): '相', ('木', '木'): '林', ('木', '子'): '李',
    ('火', '容'): '熔', ('日', '月'): '明', ('日', '青'): '晴', ('目', '青'): '睛',
    ('宀', '子'): '字', ('宀', '玉'): '宝', ('忄', '青'): '情', ('王', '里'): '理',
    ('王', '令'): '玲', ('王', '林'): '琳', ('王', '册'): '珊', ('文', '武'): '斌',
    ('弓', '长'): '张', ('弓', '長'): '張', ('立', '里'): '童', ('木', '易'): '杨',
}
_RADICALS = {
    '金': '钅', '釒': '金', '水': '氵', '三点水': '氵', '手': '扌',
    '言': '讠', '訁': '言', '人': '亻', '单人': '亻', '草': '艹', '心': '忄',
}
_COMPONENT_HINT = re.compile(r'偏旁|部首|[上下左右](?:边|面)|字[旁头底]')
_SHAPE = re.compile(_COMPONENT_HINT.pattern + r'|的.{1,2}\s*(?:[,，、]|是)')
_SHAPE_SUBJECT = re.compile(
    r'^(?:把|将)?\s*(?P<word>[\u3400-\u9fff]+?)(?:的(?P<both>两个)?(?P<character>[\u3400-\u9fff]))?'
    r'\s*(?:[，,、:：]|(?:改?成|应该)?是|(?:左|上)(?=[边面]))\s*(?P<description>.*)$',
)
_COMPONENT_PAIR = re.compile(
    r'(?P<first>[左上])(?:边|面)?\s*(?:是|一个|为)?\s*(?P<a>[^，,、；;]+?)'
    r'[\s，,、；;]*(?P<second>[右下])(?:边|面)?\s*(?:是|一个|为)?\s*(?P<b>.+)$',
)
_RADICAL_PAIR = re.compile(
    r'^(?:是)?(?P<a>三点水|单人|[\u3400-\u9fff](?:字(?:旁|头|底)|旁|头|部首))'
    r'[\s，,、]*(?:[右下](?:边|面)?|加(?:上)?)?\s*(?:是|一个|为)?\s*(?P<b>.+)$',
)


def _component(raw, *, radical=False):
    value = raw.strip(_EDGE + _QUOTES)
    if radical:
        value = re.sub(r'(?:字?(?:旁|头|底)|部首)$', '', _command(value))
        return _RADICALS.get(value, value)
    if len(value) == 1 and _CJK.fullmatch(value):
        return value
    example = re.fullmatch(r'[\u3400-\u9fff]+的([\u3400-\u9fff])', value)
    return example[1] if example else ''


def _shape_edit(raw, command):
    if not _SHAPE.search(command):
        return None
    subject = _SHAPE_SUBJECT.fullmatch(command)
    if not subject:
        return None
    start = subject.start('description')
    if command[start - 1:start] in ('左', '上'):
        start -= 1
    description = raw[start:].strip(_EDGE)
    normalized = _command(description)
    pair = _COMPONENT_PAIR.search(normalized)
    if pair:
        if (pair['first'], pair['second']) not in (('左', '右'), ('上', '下')):
            return None
    else:
        pair = _RADICAL_PAIR.fullmatch(normalized)
    if pair:
        first = _field(description, pair, 'a')
        left = _component(first, radical=True)
        right = _component(_field(description, pair, 'b', last=True))
        character = _COMPONENTS.get((left, right)) or _COMPONENTS.get((first, right))
    else:
        character = _component(description)
    if not character:
        return None

    word = _field(raw, subject, 'word')
    old_char = _field(raw, subject, 'character')
    if not old_char:
        return Edit('replace', word, character) if len(word) == 1 else None
    positions = [index for index, char in enumerate(word) if char == old_char]
    if subject['both'] and len(positions) == 2:
        return Edit('replace', word, word.replace(old_char, character))
    if len(positions) != 1:
        return None
    index = positions[0]
    return Edit('replace', word, word[:index] + character + word[index + 1:])


@dataclass
class Continuation:
    instruction: str
    strict: bool
    deadline: float

    def append(self, text):
        if not self.instruction:
            return text
        # Preserve word boundaries when VAD cuts an English spelling or phrase.
        separator = ' ' if self.instruction[-1:].isascii() or text[:1].isascii() else ''
        return self.instruction + separator + text
