"""Dictionary import, hot words, and persistent Chinese IME learning."""

import csv
import json
import logging
import math
import os
import re
import unicodedata
import zlib
from bisect import bisect_left
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile
from threading import RLock
from time import sleep, time
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile

from resource_path import get_hot_words_path, get_hot_words_private_path, get_persistent_data_path


SCEL_HEADERS = (b'\x40\x15\x00\x00\x44\x43\x53\x01', b'\x40\x15\x00\x00\x45\x43\x53\x01')
_QCEL_HEADERS = (b'\x40\x15\x00\x00QCS\x01',)
_QPYD_HEADERS = (b'\x40\x15\x00\x00', b'\x30\x00\x00\x00')
_ZIP_HEADERS = (b'PK\x03\x04', b'PK\x05\x06')
_PINYIN_START = 0x1540
_WORD_START = 0x2628
_EXTENDED_WORD_START = 0x26C4
_UINT16 = Struct('<H')
_UINT32 = Struct('<I')
_PAIR = Struct('<HH')
_MS_HEADER = Struct('<4I')
_MS_RECORD = Struct('<IHB')
_SGPU_HEADER = Struct('<6I')
_QPYD_INDEX = Struct('<BB4xI')
_HAN = re.compile(r'[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
_PINYIN_FIELD = re.compile(r"[a-züv:'’ 1-5]+", re.IGNORECASE)
_RIME_METADATA = re.compile(r'^(?:name|version|sort|use_preset_vocabulary|columns)\s*:')
_BINARY_ERROR = 'Encrypted or unsupported binary dictionary. Export an unencrypted dictionary or a text file.'
_MAX_ARCHIVE_FILES = 100
_MAX_EXPANDED_BYTES = 64 * 1024 * 1024
_MAX_ENTRIES = 50_000
_MAX_BIGRAM_PREVIOUS = 3000
_MAX_BIGRAM_NEXT = 12
_SOURCE_BONUS = {'sogou': 0, 'user': 2, 'hotword': 4}
_SOURCE_CODE = {'sogou': 's', 'user': 'u', 'hotword': 'h'}
_SOURCE_NAME = {code: name for name, code in _SOURCE_CODE.items()}
_MATCH_PRIORITY = {'exact': 0, 'initials': 1, 'prefix': 2}
_LOG = logging.getLogger(__name__)


def default_user_lexicon_path() -> Path:
    return Path(get_persistent_data_path('vr_overlay/user_lexicon.json'))


def is_chinese_phrase(word: str) -> bool:
    return bool(word) and all(_HAN.fullmatch(char) for char in word)


def _syllables(pinyin):
    normalized = unicodedata.normalize('NFC', pinyin.lower()).replace('u:', 'v').replace('ü', 'v')
    return re.findall('[a-z]+', re.sub(r'[1-5]', ' ', normalized))


def _word_syllables(word):
    from pypinyin import lazy_pinyin

    return _syllables(' '.join(lazy_pinyin(word)))


def _reading(word, pinyin='', *, expand_short=False):
    syllables = _syllables(pinyin)
    joined = ''.join(syllables)
    if len(syllables) < 2:
        natural = _word_syllables(word)
        full = ''.join(natural)
        initials = ''.join(part[0] for part in natural)
        if not joined or joined == full or (expand_short and (full.startswith(joined) or joined == initials)):
            return full, initials
    return joined, ''.join(part[0] for part in syllables)


def _decode_utf16(raw):
    try:
        return raw.decode('utf-16le').strip()
    except UnicodeDecodeError:
        return ''


def _scel_entries(raw):
    if len(raw) < _WORD_START or not raw.startswith(SCEL_HEADERS + _QCEL_HEADERS):
        raise ValueError('Invalid or truncated Sogou .scel header')

    word_start = _WORD_START
    # Extended headers may pad the pinyin table to 0x26C4. Also accept
    # dictionaries with the extended signature and the original group offset.
    if (raw.startswith(SCEL_HEADERS[1]) and len(raw) >= _EXTENDED_WORD_START
            and raw[_WORD_START:_WORD_START + 2] == b'\0\0'):
        word_start = _EXTENDED_WORD_START

    offset = _PINYIN_START
    if offset + _PAIR.size <= word_start:
        count, reserved = _PAIR.unpack_from(raw, offset)
        if count and not reserved:
            offset += _PAIR.size
    pinyin = {}
    while offset + _PAIR.size <= word_start:
        index, length = _PAIR.unpack_from(raw, offset)
        offset += _PAIR.size
        end = offset + length
        if end > word_start:
            break
        if length % 2 == 0:
            reading = ''.join(_syllables(_decode_utf16(raw[offset:end])))
            if reading:
                pinyin[index] = reading
        offset = end

    offset = word_start
    size = len(raw)
    while offset + _PAIR.size <= size:
        same, length = _PAIR.unpack_from(raw, offset)
        offset += _PAIR.size
        end = offset + length
        if end > size:
            return
        syllables = [pinyin.get(index, '') for (index,) in _UINT16.iter_unpack(raw[offset:end])] if length % 2 == 0 else []
        joined = ''.join(syllables) if syllables and all(syllables) else ''
        initials = ''.join(part[0] for part in syllables) if joined else ''
        offset = end
        for _ in range(same):
            if offset + _UINT16.size > size:
                return
            word_len = _UINT16.unpack_from(raw, offset)[0]
            offset += _UINT16.size
            end = offset + word_len
            if end + _UINT16.size > size:
                return
            word = _decode_utf16(raw[offset:end]) if word_len % 2 == 0 else ''
            ext_len = _UINT16.unpack_from(raw, end)[0]
            offset = end + _UINT16.size + ext_len
            if offset > size:
                return
            if joined and word and word.isprintable():
                freq = _UINT16.unpack_from(raw, offset - ext_len)[0] if ext_len >= 2 else 1
                yield joined, word, freq, initials


def parse_sogou_scel(raw: bytes) -> list[tuple[str, str, int]]:
    return [(pinyin, word, freq) for pinyin, word, freq, _ in _scel_entries(raw)]


def _text_lines(text):
    in_header = False
    for line in text.lstrip('\ufeff').splitlines():
        line = line.strip()
        if line == '---':
            in_header = True
        elif line == '...':
            in_header = False
        elif not in_header and line and not line.startswith(('#', ';', '//')) and not _RIME_METADATA.match(line):
            yield line


def _dictionary_entry(word, pinyin='', freq=1, *, chinese_only=False):
    if not isinstance(word, str) or not isinstance(pinyin, str):
        return
    word, pinyin = word.strip(), pinyin.strip()
    if not _HAN.search(word) or not word.isprintable() or (chinese_only and not is_chinese_phrase(word)):
        return
    if pinyin and (not _PINYIN_FIELD.fullmatch(pinyin) or not _syllables(pinyin)):
        return
    if type(freq) not in (int, float, str):
        freq = 1
    try:
        freq = max(0, min(int(freq), 9_999_999_999))
    except (ValueError, OverflowError):
        freq = 1
    joined, initials = _reading(word, pinyin)
    if joined:
        return joined, word, freq, initials


def _text_entries(text):
    for line in _text_lines(text):
        if '\t' in line:
            fields = line.split('\t')
        elif '=' in line:
            fields = line.split('=', 1)
        elif ',' in line or '，' in line:
            try:
                fields = next(csv.reader([line.replace('，', ',')], skipinitialspace=True, strict=True))
            except csv.Error:
                continue
        else:
            fields = line.split()
        fields = [field.strip() for field in fields]
        freq = 1
        if len(fields) > 1 and re.fullmatch('[0-9]+', fields[-1]):
            freq = fields.pop()[:10]
        elif len(fields) == 3 and any(sep in line for sep in ('\t', ',', '，')):
            freq = fields.pop()
        words = [index for index, field in enumerate(fields) if _HAN.search(field)]
        if len(words) != 1 or words[0] not in (0, len(fields) - 1):
            continue
        if any(sep in line for sep in ('\t', ',', '，', '=')) and len(fields) > 2:
            continue
        word = fields.pop(words[0])
        entry = _dictionary_entry(word, ' '.join(fields), freq)
        if entry:
            yield entry


def parse_text_lexicon(text: str) -> list[tuple[str, str, int]]:
    return [(pinyin, word, freq) for pinyin, word, freq, _ in _text_entries(text)]


def _decode_text(raw):
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        encodings = ('utf-16',)
    elif b'\0' not in raw:
        encodings = ('utf-8-sig', 'gb18030')
    else:
        encodings = []
        if len(raw) % 2 == 0:
            # ASCII pinyin and separators in UTF-16 put NULs in the high-byte lane.
            lanes = []
            for lane, encoding in ((1, 'utf-16le'), (0, 'utf-16be')):
                zeros = raw[lane::2].count(0)
                ascii_fields = b'\t\r\n 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
                if zeros and any(raw[index] == 0 and raw[index ^ 1] in ascii_fields
                                 for index in range(lane, len(raw), 2)):
                    lanes.append((zeros, encoding))
            encodings = [encoding for _, encoding in sorted(lanes, key=lambda pair: -pair[0])]
    for encoding in encodings:
        try:
            decoded = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if all(char.isprintable() or char in '\ufeff\t\r\n' for char in decoded):
            return decoded
    raise ValueError(_BINARY_ERROR)


def _json_entries(text):
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise ValueError('Invalid JSON dictionary') from error

    def rows(value):
        if isinstance(value, str):
            yield value, '', 1
        elif isinstance(value, dict):
            for key in ('word', 'text', 'phrase'):
                if key in value:
                    yield value[key], value.get('pinyin', ''), value.get('freq', 1)
                    return
            for word, attributes in value.items():
                if isinstance(attributes, dict):
                    yield word, attributes.get('pinyin', ''), attributes.get('freq', 1)
                elif isinstance(attributes, str) and not attributes.isdecimal():
                    yield word, attributes, 1
                    if _PINYIN_FIELD.fullmatch(word):
                        yield attributes, word, 1
                else:
                    yield word, '', attributes

    if isinstance(data, dict):
        for key in ('entries', 'words'):
            if isinstance(data.get(key), (list, dict)):
                data = data[key]
                break
    for value in data if isinstance(data, list) else (data,):
        for word, pinyin, freq in rows(value):
            entry = _dictionary_entry(word, pinyin, freq, chinese_only=True)
            if entry:
                yield entry


def _zlib_at(raw, offset):
    if offset + 2 > len(raw):
        return False
    method, flags = raw[offset:offset + 2]
    return method & 0x0F == 8 and method >> 4 <= 7 and (method * 256 + flags) % 31 == 0 and not flags & 0x20


def _qpyd_stream_offset(raw):
    if len(raw) >= 0x3C:
        offset, = _UINT32.unpack_from(raw, 0x38)
        if offset >= 0x3C and _zlib_at(raw, offset):
            return offset
    if raw.startswith(_QPYD_HEADERS):
        for offset in (0x38, 0x30, 4):
            if _zlib_at(raw, offset):
                return offset
    return None


def _qpyd_entries(raw, offset):
    if offset is None:
        raise ValueError('Invalid QQ QPYD compressed dictionary')
    inflater = zlib.decompressobj()
    try:
        payload = inflater.decompress(memoryview(raw)[offset:], _MAX_EXPANDED_BYTES + 1)
    except zlib.error as error:
        raise ValueError('Invalid QQ QPYD compressed dictionary') from error
    if len(payload) > _MAX_EXPANDED_BYTES or not inflater.eof:
        raise ValueError('Truncated QQ QPYD dictionary or expanded data exceeds 64 MB')
    count = _UINT32.unpack_from(raw, 0x44)[0] if offset >= 0x48 else 0
    if not count:
        yield from _text_entries(_decode_text(payload))
        return
    table_end = count * _QPYD_INDEX.size
    if table_end > len(payload):
        raise ValueError('Truncated QQ QPYD index')
    for index in range(0, table_end, _QPYD_INDEX.size):
        pinyin_size, word_size, start = _QPYD_INDEX.unpack_from(payload, index)
        split = start + pinyin_size
        end = split + word_size
        if start < table_end or end > len(payload) or word_size % 2 or not pinyin_size or not word_size:
            raise ValueError('Invalid QQ QPYD record bounds')
        try:
            pinyin = payload[start:split].decode('ascii')
        except UnicodeDecodeError:
            continue
        entry = _dictionary_entry(_decode_utf16(payload[split:end]), pinyin)
        if entry:
            yield entry


# Baidu uses implicit tables of initial and final indices in the word records.
_BAIDU_INITIALS = ('c d b f g h ch j k l m n'.split() + [''] + 'p q r s t sh zh w x y z'.split())
_BAIDU_FINALS = 'uang iang iong ang eng ian iao ing ong uai uan ai an ao ei en er ua ie in iu ou ia ue ui un uo a e i o u v'.split()


def _bdict_entries(raw):
    offset = 0x350
    if len(raw) < offset:
        raise ValueError('Truncated Baidu BDICT header')
    while offset + 4 <= len(raw):
        length, freq = _PAIR.unpack_from(raw, offset)
        offset += 4
        if not length and not freq:
            break
        if not length or offset >= len(raw):
            raise ValueError('Invalid Baidu BDICT record')
        if raw.startswith(b'\0\0', offset):
            if offset + 4 > len(raw):
                raise ValueError('Truncated Baidu BDICT record')
            word_length, = _UINT16.unpack_from(raw, offset + 2)
            offset += 4
            split = offset + 2 * length
            end = split + 2 * word_length
            pinyin = _decode_utf16(raw[offset:split]) if end <= len(raw) else ''
        elif raw[offset] >= len(_BAIDU_INITIALS) and raw[offset] != 0xff:
            # ASCII-only rows contain no Chinese word to import.
            offset += length
            if offset > len(raw):
                raise ValueError('Truncated Baidu BDICT record')
            continue
        else:
            split = offset + 2 * length
            end = split + 2 * length
            syllables = []
            if end <= len(raw):
                for initial, final in zip(raw[offset:split:2], raw[offset + 1:split:2]):
                    if initial == 0xff and (65 <= final <= 90 or 97 <= final <= 122):
                        syllables.append(chr(final))
                    elif initial < len(_BAIDU_INITIALS) and final < len(_BAIDU_FINALS):
                        syllables.append(_BAIDU_INITIALS[initial] + _BAIDU_FINALS[final])
                    else:
                        raise ValueError('Invalid Baidu BDICT pinyin index')
            pinyin = ' '.join(syllables)
        if end > len(raw):
            raise ValueError('Truncated Baidu BDICT record')
        entry = _dictionary_entry(_decode_utf16(raw[split:end]), pinyin, freq)
        if entry:
            yield entry
        offset = end


def _ms_entries(raw):
    # The 1607 and 1703+ custom-phrase formats place the index fields
    # at different offsets and use 8- and 16-byte record headers.
    for header in (0x10, 0x0C):
        if header + _MS_HEADER.size > len(raw):
            continue
        table, start, end, count = _MS_HEADER.unpack_from(raw, header)
        if not (header + _MS_HEADER.size <= table < start < end <= len(raw)
                and table + count * 4 == start):
            continue
        for index in range(table, start, 4):
            left = start + _UINT32.unpack_from(raw, index)[0]
            right = start + _UINT32.unpack_from(raw, index + 4)[0] if index + 4 < start else end
            if not start <= left <= right - 8 or right > end:
                raise ValueError('Invalid Microsoft Pinyin phrase index')
            magic, word_offset, freq = _MS_RECORD.unpack_from(raw, left)
            pinyin_offset = {0x00080008: 8, 0x00100010: 16}.get(magic)
            split = left + word_offset
            if (pinyin_offset is None or word_offset < pinyin_offset + 2 or word_offset % 2
                    or split + 2 > right or raw[split - 2:split] != b'\0\0'
                    or raw[right - 2:right] != b'\0\0'):
                raise ValueError('Invalid Microsoft Pinyin phrase record')
            pinyin = _decode_utf16(raw[left + pinyin_offset:split - 2])
            entry = _dictionary_entry(_decode_utf16(raw[split:right - 2]), pinyin, freq)
            if entry:
                yield entry
        return
    if raw.startswith(b'proto'):
        yield from _utf16_backup_entries(raw[5:])
        return
    raise ValueError('Invalid or truncated Microsoft Pinyin dictionary header')


def _utf16_backup_entries(payload):
    # Some unencrypted backups are an entire UTF-16LE word list after the magic.
    # Validate every line before accepting any words from this layout.
    try:
        decoded = payload.decode('utf-16le').removeprefix('\ufeff')
    except UnicodeDecodeError as error:
        raise ValueError(_BINARY_ERROR) from error
    if '\0' in decoded:
        records = decoded.removesuffix('\0').split('\0')
        if not all(records):
            raise ValueError(_BINARY_ERROR)
        decoded = '\n'.join(records)
    if not all(char.isprintable() or char in '\t\r\n' for char in decoded):
        raise ValueError(_BINARY_ERROR)
    found = False
    for line in decoded.splitlines():
        if not line.strip():
            continue
        entry = next(_text_entries(line), None)
        if not entry or not is_chinese_phrase(entry[1]):
            raise ValueError(_BINARY_ERROR)
        found = True
        yield entry
    if not found:
        raise ValueError(_BINARY_ERROR)


def _sgpu_entries(raw):
    if len(raw) >= 0x50:
        declared_size, = _UINT32.unpack_from(raw, 0x10)
        table, table_size, count, start, total, used = _SGPU_HEADER.unpack_from(raw, 0x38)
        if (declared_size == len(raw) and 0x50 <= table <= start
                and 0 < count * 4 <= table_size == start - table
                and start + total == len(raw) and 0 < used <= total):
            end = start + used
            for index in range(table, table + count * 4, 4):
                record = start + _UINT32.unpack_from(raw, index)[0]
                if record + 15 > end:
                    raise ValueError(_BINARY_ERROR)
                freq, = _UINT16.unpack_from(raw, record)
                code_size, = _UINT16.unpack_from(raw, record + 9)
                sizes = record + 11 + code_size
                if not code_size or code_size % 2 or sizes + 4 > end:
                    raise ValueError(_BINARY_ERROR)
                word_size, = _UINT16.unpack_from(raw, sizes + 2)
                word_end = sizes + 4 + word_size
                if not word_size or word_size % 2 or word_end > end:
                    raise ValueError(_BINARY_ERROR)
                word = _decode_utf16(raw[sizes + 4:word_end])
                if not word or not word.isprintable() or any(
                    part >= 512 for (part,) in _UINT16.iter_unpack(raw[record + 11:sizes])
                ):
                    raise ValueError(_BINARY_ERROR)
                entry = _dictionary_entry(word, freq=freq)
                if entry:
                    yield entry
            return
    yield from _utf16_backup_entries(raw[4:])


def _dictionary_parser(raw, filename):
    filename = filename.lower()
    if raw.startswith(SCEL_HEADERS + _QCEL_HEADERS):
        label = 'qq_qcel' if raw.startswith(_QCEL_HEADERS) or filename.endswith('.qcel') else 'sogou_scel'
        return label, _scel_entries(raw)
    if raw.startswith(b'bipt'):
        return 'baidu_bdict', _bdict_entries(raw)
    if raw.startswith((b'mschxudp', b'proto')):
        return 'ms_pinyin_dat', _ms_entries(raw)
    if raw.startswith(b'SGPU'):
        return 'sogou_bin', _sgpu_entries(raw)
    stream = _qpyd_stream_offset(raw)
    if stream is not None or raw.startswith(_QPYD_HEADERS):
        return 'qq_qpyd', _qpyd_entries(raw, stream)
    text = _decode_text(raw)
    if filename.endswith('.json') or text.lstrip().startswith('{') or (
        text.lstrip().startswith('[') and not re.match(r'\[[\w .-]+\][ \t]*\r?\n', text.lstrip())
    ):
        return 'json', _json_entries(text)
    rime = any(line.strip() in ('---', '...') or _RIME_METADATA.match(line.strip())
               for line in text.splitlines())
    return ('rime_yaml' if rime else 'text'), _text_entries(text)


class _ArchiveLimit(ValueError):
    pass


class _ArchiveImport:
    def __init__(self):
        self.remaining_files = _MAX_ARCHIVE_FILES
        self.remaining_bytes = _MAX_EXPANDED_BYTES
        self.skipped_files = []

    def read(self, raw, prefix=''):
        try:
            with ZipFile(BytesIO(raw)) as archive:
                files = [member for member in archive.infolist() if not member.is_dir()]
                self.remaining_files -= len(files)
                if self.remaining_files < 0:
                    raise _ArchiveLimit('ZIP dictionaries may contain at most 100 files')
                self.remaining_bytes -= sum(member.file_size for member in files)
                if self.remaining_bytes < 0:
                    raise _ArchiveLimit('ZIP dictionary uncompressed size exceeds 64 MB')
                for member in files:
                    if '__MACOSX' in member.filename.replace('\\', '/').split('/'):
                        continue
                    name = prefix + member.filename
                    try:
                        with archive.open(member) as stream:
                            data = stream.read(member.file_size + 1)
                        if len(data) != member.file_size:
                            raise BadZipFile('Invalid ZIP member size')
                        if data.startswith(_ZIP_HEADERS):
                            yield from self.read(data, name + '/')
                            continue
                        _, parsed = _dictionary_parser(data, member.filename)
                        entries = list(parsed)
                        if entries:
                            yield from entries
                        else:
                            self.skipped_files.append(name)
                    except _ArchiveLimit:
                        raise
                    except (ValueError, BadZipFile, RuntimeError, OSError, EOFError, zlib.error):
                        self.skipped_files.append(name)
        except (BadZipFile, OSError, EOFError) as error:
            raise ValueError('Invalid or truncated ZIP dictionary') from error


class _Entry(NamedTuple):
    word: str
    pinyin: str
    initials: str
    count: int
    last_used: float
    source: str
    base_freq: int


class _Snapshot:
    """Compact JSON columns keep cold loads free of per-entry index building."""

    def __init__(self, data):
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('Unsupported VR keyboard dictionary format')
        self.sources = data['source']
        if not all(isinstance(data[key], str) for key in ('word', 'pinyin', 'initials', 'source')):
            raise ValueError('Invalid VR keyboard dictionary columns')
        self.words = data['word'].split('\n') if self.sources else []
        self.readings = data['pinyin'].split('\n') if self.sources else []
        self.initials = data['initials'].split('\n') if self.sources else []
        self.initial_order = data['initial_order']
        self.frequencies = data['base_freq']
        usage = data['usage']
        if (not isinstance(usage, dict) or set(self.sources) - _SOURCE_NAME.keys()
                or not isinstance(self.initial_order, list) or not isinstance(self.frequencies, list)
                or any(len(column) != len(self.sources) for column in
                       (self.words, self.readings, self.initials, self.initial_order, self.frequencies))):
            raise ValueError('Invalid VR keyboard dictionary entries')
        self.usage = {int(index): pair for index, pair in usage.items()}
        self.bigrams = data.get('bigrams', {})
        if not isinstance(self.bigrams, dict):
            raise ValueError('Invalid VR keyboard bigrams')

    @classmethod
    def encode(cls, entries, bigrams=None):
        rows = sorted(entries, key=lambda entry: entry.pinyin)
        data = {
            'version': 1,
            'word': '\n'.join(entry.word for entry in rows),
            'pinyin': '\n'.join(entry.pinyin for entry in rows),
            'initials': '\n'.join(entry.initials for entry in rows),
            'initial_order': sorted(range(len(rows)), key=lambda index: rows[index].initials),
            'source': ''.join(_SOURCE_CODE[entry.source] for entry in rows),
            'base_freq': [entry.base_freq for entry in rows],
            'usage': {str(index): (entry.count, entry.last_used) for index, entry in enumerate(rows) if entry.count},
        }
        if bigrams:
            data['bigrams'] = bigrams
        return data

    def entry(self, index):
        count, last_used = self.usage.get(index, (0, 0))
        return _Entry(self.words[index], self.readings[index], self.initials[index],
                      count, last_used, _SOURCE_NAME[self.sources[index]], self.frequencies[index])

    def matches(self, key, allow_initials, allow_prefix):
        upper = key + ('{' if allow_prefix else '\0')
        start = bisect_left(self.readings, key)
        stop = bisect_left(self.readings, upper, lo=start)
        for index in range(start, stop):
            yield self.entry(index), 'exact' if self.readings[index] == key else 'prefix'
        if allow_initials:
            start = bisect_left(self.initial_order, key, key=self.initials.__getitem__)
            stop = bisect_left(self.initial_order, upper, lo=start, key=self.initials.__getitem__)
            for index in self.initial_order[start:stop]:
                if self.initials[index] == key:
                    if self.readings[index] != key:
                        yield self.entry(index), 'initials'
                elif not self.readings[index].startswith(key):
                    yield self.entry(index), 'prefix'


def _frecency(count, last_used, now):
    age_days = max(0, now - last_used) / 86400
    return 6 * math.log1p(count) + (8 * math.exp(-age_days / 14) if count else 0)


def _score(entry, now):
    return (_SOURCE_BONUS[entry.source] + math.log1p(entry.base_freq)
            + _frecency(entry.count, entry.last_used, now))


def _valid_bigram_word(word):
    return isinstance(word, str) and 1 <= len(word) <= 8 and is_chinese_phrase(word)


def _stamp(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size, stat.st_ino
    except FileNotFoundError:
        return None


@contextmanager
def _writer_lock(path):
    # Hold a stable sidecar lock across reload, mutation, and atomic replacement.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield


class UserLexiconStore:
    """Local vocabulary with process-safe writes and live readers."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else default_user_lexicon_path()
        self._lock = RLock()
        self._stamp = None
        self._snapshot = _Snapshot(_Snapshot.encode(()))
        self._entries = None
        self._hot_words = self._snapshot
        self._hot_stamps = None
        self._revision = 0

    def _reload_entries(self):
        stamp = _stamp(self.path)
        if stamp == self._stamp:
            return False
        try:
            data = json.loads(self.path.read_bytes()) if stamp else _Snapshot.encode(())
        except FileNotFoundError:
            # A writer may have replaced the file between stat and open.
            return False
        self._snapshot = _Snapshot(data)
        self._entries = None
        self._stamp = stamp
        self._revision += 1
        return True

    def _read_latest(self):
        try:
            self._reload_entries()
        except (OSError, ValueError, TypeError, KeyError) as error:
            _LOG.debug('Could not read VR user lexicon: %s', type(error).__name__)

    def maybe_reload(self) -> int:
        """Refresh changed files and return a revision for candidate caches."""
        with self._lock:
            self._read_latest()
            try:
                paths = (Path(get_hot_words_path('zh-cn.txt')), Path(get_hot_words_private_path('zh-cn.txt')))
                stamps = tuple((path, _stamp(path)) for path in paths)
                if stamps != self._hot_stamps:
                    self._hot_words = _Snapshot(_Snapshot.encode(
                        _Entry(word, pinyin, initials, 0, 0, 'hotword', freq)
                        for path, stamp in stamps if stamp
                        for pinyin, word, freq, initials in _text_entries(path.read_text(encoding='utf-8-sig'))
                    ))
                    self._hot_stamps = stamps
                    self._revision += 1
            except (OSError, ValueError) as error:
                _LOG.debug('Could not read Chinese hot words: %s', type(error).__name__)
            return self._revision

    def _save(self, entries, bigrams=None):
        if len(entries) > _MAX_ENTRIES:
            now = time()
            best = sorted(entries, key=lambda key: _score(entries[key], now), reverse=True)
            entries = {key: entries[key] for key in best[:_MAX_ENTRIES]}
        if bigrams is None:
            bigrams = self._snapshot.bigrams
        data = _Snapshot.encode(entries.values(), bigrams)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
                file.close()
                for attempt in range(5):
                    try:
                        os.replace(temporary, self.path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        sleep(.01)
            finally:
                file.close()
                temporary.unlink(missing_ok=True)
        self._entries = entries
        self._snapshot = _Snapshot(data)
        self._stamp = _stamp(self.path)
        self._revision += 1

    def _current_entries(self):
        if self._entries is None:
            entries = map(self._snapshot.entry, range(len(self._snapshot.sources)))
            self._entries = {(entry.word, entry.pinyin, entry.source): entry for entry in entries}
        return self._entries

    def record_usage(self, word: str, pinyin: str = '', *, source: str = 'user') -> None:
        if source not in _SOURCE_BONUS:
            raise ValueError('Invalid lexicon source')
        word = word.strip()
        if not word or not word.isprintable():
            return
        pinyin, initials = _reading(word, pinyin, expand_short=True)
        if not pinyin:
            return
        with self._lock, _writer_lock(self.path):
            self._reload_entries()
            entries = self._current_entries().copy()
            key = (word, pinyin, source)
            previous = entries.get(key)
            count = previous.count + 1 if previous else 1
            base_freq = previous.base_freq if previous else 1
            entries[key] = _Entry(word, pinyin, initials, count, time(), source, base_freq)
            self._save(entries)

    def import_bytes(self, data: bytes, filename: str = '') -> dict:
        archive = None
        if data.startswith(_ZIP_HEADERS):
            archive = _ArchiveImport()
            format_name, parsed = 'zip', archive.read(data)
        else:
            format_name, parsed = _dictionary_parser(data, filename)
        imported = {}
        for reading, word, freq, initials in parsed:
            key = (word, reading, 'sogou')
            previous = imported.get(key)
            if previous is None or previous.base_freq < freq:
                imported[key] = _Entry(word, reading, initials, 0, 0, 'sogou', freq)
        if not imported:
            if format_name == 'sogou_bin' or (format_name == 'text' and filename.lower().endswith('.bin')):
                raise ValueError(_BINARY_ERROR)
            raise ValueError('The dictionary has no valid entries')
        with self._lock, _writer_lock(self.path):
            self._reload_entries()
            entries = self._current_entries().copy()
            for key, entry in imported.items():
                previous = entries.get(key)
                if previous:
                    entry = entry._replace(count=previous.count, last_used=previous.last_used,
                                           base_freq=max(previous.base_freq, entry.base_freq))
                entries[key] = entry
            self._save(entries)
            stats = self._stats()
            stats.pop('path')
            result = {'imported': len(imported.keys() & self._entries.keys()), 'format': format_name, **stats}
            if archive is not None:
                result['skipped_files'] = archive.skipped_files
            return result

    def record_bigram(self, prev_word: str, next_word: str) -> None:
        if not (_valid_bigram_word(prev_word) and _valid_bigram_word(next_word)):
            return
        with self._lock, _writer_lock(self.path):
            self._reload_entries()
            bigrams = self._snapshot.bigrams.copy()
            continuations = {word: (count, last_used) for word, count, last_used in bigrams.get(prev_word, ())}
            now = time()
            count = continuations.get(next_word, (0, 0))[0]
            continuations[next_word] = count + 1, now
            ranked = sorted(continuations.items(), key=lambda item: (-_frecency(*item[1], now), item[0]))
            bigrams[prev_word] = [[word, *usage] for word, usage in ranked[:_MAX_BIGRAM_NEXT]]
            if len(bigrams) > _MAX_BIGRAM_PREVIOUS:
                best = sorted(bigrams, key=lambda word: (
                    -max(_frecency(count, last_used, now) for _, count, last_used in bigrams[word]), word
                ))
                bigrams = {word: bigrams[word] for word in best[:_MAX_BIGRAM_PREVIOUS]}
            self._save(self._current_entries(), bigrams)

    def predict_next(self, prev_word: str, limit: int = 12) -> list[str]:
        if not _valid_bigram_word(prev_word) or limit <= 0:
            return []
        with self._lock:
            self.maybe_reload()
            snapshot, hot_words = self._snapshot, self._hot_words
        now = time()
        learned = sorted(snapshot.bigrams.get(prev_word, ()),
                         key=lambda row: (-_frecency(row[1], row[2], now), row[0]))
        predictions = dict.fromkeys(row[0] for row in learned)
        if len(predictions) < limit:
            suffixes = {}
            for lexicon in (snapshot, hot_words):
                for index, word in enumerate(lexicon.words):
                    if not word.startswith(prev_word):
                        continue
                    suffix = word[len(prev_word):]
                    if is_chinese_phrase(suffix) and suffix not in predictions:
                        score = _score(lexicon.entry(index), now)
                        suffixes[suffix] = max(score, suffixes.get(suffix, 0))
            predictions.update(dict.fromkeys(sorted(suffixes, key=lambda word: (-suffixes[word], word))))
        return list(predictions)[:limit]

    def clear(self, source: str = 'all') -> dict:
        if source not in ('all', 'sogou', 'user'):
            raise ValueError('Invalid lexicon source')
        with self._lock, _writer_lock(self.path):
            try:
                self._reload_entries()
            except (ValueError, TypeError, KeyError):
                if source != 'all':
                    raise
            entries = {} if source == 'all' else {
                key: entry for key, entry in self._current_entries().items() if entry.source != source
            }
            self._save(entries, {} if source in ('all', 'user') else None)
            return self._stats()

    def _stats(self):
        sources = self._snapshot.sources
        sogou_count = sources.count(_SOURCE_CODE['sogou'])
        user_count = sources.count(_SOURCE_CODE['user'])
        return {'total': len(sources), 'sogou_count': sogou_count,
                'user_count': user_count, 'path': str(self.path)}

    def stats(self) -> dict:
        with self._lock:
            self._read_latest()
            return self._stats()

    def lookup(self, key: str, *, allow_initials: bool = True, allow_prefix: bool = True) -> list[tuple[str, float, str]]:
        key = ''.join(_syllables(key))
        if not key:
            return []
        with self._lock:
            self.maybe_reload()
            snapshots = self._snapshot, self._hot_words
        now = time()
        matches = [(entry.word, _score(entry, now), kind) for snapshot in snapshots
                   for entry, kind in snapshot.matches(key, allow_initials, allow_prefix)]
        matches.sort(key=lambda item: (_MATCH_PRIORITY[item[2]], -item[1], item[0]))
        unique = {}
        for match in matches:
            unique.setdefault(match[0], match)
        return list(unique.values())
