"""Offline tests for dictionary import, VR IME learning, and raw Enter."""

import json
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from io import BytesIO
from struct import pack
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from vr_overlay import keyboard_ime, user_lexicon
from vr_overlay.keyboard_ime import IMEAction, TrilingualIME, _PinyinLexicon
from vr_overlay.user_lexicon import UserLexiconStore, parse_sogou_scel, parse_text_lexicon


def make_scel(*, extended=False, marker=True, original_offset=False):
    word_start = 0x26C4 if extended and not original_offset else 0x2628
    header = bytearray(0x1540)
    header[:8] = b'\x40\x15\x00\x00' + (b'ECS\x01' if extended else b'DCS\x01')
    if marker:
        header.extend(b'\x9d\x01\x00\x00')
    for index, pinyin in enumerate(('ni', 'hao', 'NÜ', 'hai')):
        reading = pinyin.encode('utf-16le')
        header.extend(pack('<HH', index, len(reading)) + reading)
    header.extend(bytes(word_start - len(header)))

    def group(indices, entries):
        data = pack('<HH', len(entries), 2 * len(indices))
        data += b''.join(pack('<H', index) for index in indices)
        for word, freq in entries:
            encoded = word.encode('utf-16le', errors='surrogatepass')
            ext = b'\0' if freq is None else pack('<H', freq) + bytes(8)
            data += pack('<H', len(encoded)) + encoded + pack('<H', len(ext)) + ext
        return data

    return bytes(header) + b''.join((
        group((0, 1), (('你好', 300), ('拟好', None), ('\ud800', 3), ('', 4))),
        group((8,), (('错', 5),)),
        group((2, 3), (('女孩', 24),)),
    ))


@pytest.fixture(autouse=True)
def isolate_lexicon(monkeypatch, tmp_path):
    monkeypatch.setenv('GANLAN_PERSISTENT_DATA_DIR', str(tmp_path / 'persistent'))
    monkeypatch.setattr(user_lexicon, 'get_hot_words_path', lambda name: str(tmp_path / 'public' / name))
    monkeypatch.setattr(user_lexicon, 'get_hot_words_private_path', lambda name: str(tmp_path / 'private' / name))


def type_keys(ime, keys):
    for key in keys:
        assert ime.input_key(key) == IMEAction()


@pytest.mark.parametrize('options', [{}, {'marker': False}, {'extended': True},
                                     {'extended': True, 'original_offset': True}])
def test_scel_parser(options):
    raw = make_scel(**options)
    assert parse_sogou_scel(raw) == [('nihao', '你好', 300), ('nihao', '拟好', 1), ('nvhai', '女孩', 24)]
    assert parse_sogou_scel(raw[:-1]) == [('nihao', '你好', 300), ('nihao', '拟好', 1)]
    for invalid in (b'bad header', b'bad!!!!!' + raw[8:], raw[:0x2000]):
        with pytest.raises(ValueError, match='header'):
            parse_sogou_scel(invalid)


def test_text_parser():
    assert parse_text_lexicon('''\ufeff# comment
        'ni'hao 你好
        ni'hao\t你好
        nihao\t你好
        你好\tnihao\t100
        nihao,拟好
        ; comment
        // comment
        女孩
        LÜ'se 绿色 42
        not_a_word
    ''') == [
        ('nihao', '你好', 1), ('nihao', '你好', 1), ('nihao', '你好', 1),
        ('nihao', '你好', 100), ('nihao', '拟好', 1), ('nvhai', '女孩', 1),
        ('lvse', '绿色', 42),
    ]


def test_persistence_frecency_hot_reload_and_clear(monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(user_lexicon, 'time', lambda: now)
    writer, reader = UserLexiconStore(), UserLexiconStore()
    assert reader.stats()['total'] == 0
    assert writer.import_bytes(make_scel()) == {
        'imported': 3, 'total': 3, 'sogou_count': 3, 'user_count': 0, 'format': 'sogou_scel',
    }
    assert reader.lookup('nihao')[0][0] == '你好'
    assert reader.lookup('nh')[0][2] == 'initials'
    assert reader.lookup('nih')[0][2] == 'prefix'
    assert not reader.lookup('nh', allow_initials=False)
    writer.record_usage('拟好', 'nh')
    writer.record_usage('拟好', 'nihao')
    assert reader.lookup('nihao')[0][0] == '拟好'
    old_score = reader.lookup('nihao')[0][1]
    now += 30 * 86400
    assert reader.lookup('nihao')[0][1] < old_score
    assert UserLexiconStore().lookup('nihao') == reader.lookup('nihao')
    assert writer.clear('sogou')['user_count'] == 1
    assert reader.lookup('nihao')[0][0] == '拟好'
    assert writer.clear('user')['total'] == 0
    assert not reader.lookup('nihao')
    writer.import_bytes('你好'.encode('utf-16'), 'sogou.txt')
    assert writer.clear()['total'] == 0


def test_concurrent_writers_merge_and_keep_highest_scores(monkeypatch):
    monkeypatch.setattr(user_lexicon, '_MAX_ENTRIES', 3)
    first, second = UserLexiconStore(), UserLexiconStore()
    with ThreadPoolExecutor(max_workers=2) as executor:
        learn = executor.submit(first.record_usage, '绿色', 'lvse')
        load = executor.submit(second.import_bytes, make_scel())
        learn.result()
        load.result()
    assert first.stats() == {'total': 3, 'sogou_count': 2, 'user_count': 1, 'path': str(first.path)}
    assert second.lookup('lvse')[0][0] == '绿色'
    assert second.lookup('nihao')[0][0] == '你好'


def test_reload_observes_writes_from_another_process():
    store = UserLexiconStore()
    ime = TrilingualIME('zh', store)
    type_keys(ime, 'nihao')
    assert ime.candidates_page[0] == '你好'
    subprocess.run(
        [sys.executable, '-c', 'import sys; from vr_overlay.user_lexicon import UserLexiconStore; '
         'UserLexiconStore().import_bytes(sys.argv[1].encode("utf-8"))', 'nihao 拟好'],
        check=True, capture_output=True, timeout=15,
    )
    assert ime.candidates_page[0] == '拟好'


def test_hot_words_refresh_without_counting_as_learned(tmp_path):
    public, private = (tmp_path / directory / 'zh-cn.txt' for directory in ('public', 'private'))
    for path in (public, private):
        path.parent.mkdir()
    store = UserLexiconStore()
    assert not store.lookup('ganlan')
    public.write_text('甘兰\n', encoding='utf-8')
    private.write_text('# 注释\n虚拟家园\n', encoding='utf-8')
    assert store.lookup('ganlan')[0][0] == '甘兰'
    assert store.lookup('xnjy')[0][0] == '虚拟家园'
    assert store.clear()['total'] == 0
    assert store.lookup('ganlan')[0][0] == '甘兰'
    private.unlink()
    assert not store.lookup('xnjy')


def test_import_reorders_an_already_visible_composition():
    ime = TrilingualIME('zh', UserLexiconStore())
    type_keys(ime, 'nihao')
    assert ime.candidates_page[0] == '你好'
    UserLexiconStore().import_bytes('nihao 拟好 2000'.encode(), 'words.txt')
    assert ime.candidates_page[0] == '拟好'
    assert ime.all_candidates == ime.candidates
    assert len(ime.candidates) == len(set(ime.candidates))
    assert ime.input_key('space') == IMEAction(commit_text='拟好')
    UserLexiconStore().clear('sogou')
    type_keys(ime, 'nihao')
    assert ime.candidates_page[0] == '拟好'


@pytest.mark.parametrize('reading,first', [('jintianzhongwu', '今天中午'), ('womingtianqu', '我明天去')])
def test_sentence_beam_returns_three_distinct_full_candidates(reading, first):
    candidates = keyboard_ime._load_lexicon('zh').candidates(reading)
    assert candidates[0].text == first
    assert len({candidate.text for candidate in candidates[:3]}) == 3
    assert all(candidate.consumed == len(reading) for candidate in candidates[:3])


def test_common_phrase_precedes_obscure_single_character():
    lexicon = _PinyinLexicon(['仙', '西安', '僊'], [40, 20, 85], [0, 4, 0],
                            {'xian': [0, 2]}, {'xian': [1]}, {})
    assert [candidate.text for candidate in lexicon.candidates('xian')] == ['西安', '仙', '僊']


@pytest.mark.parametrize('reading', ['nihaoma', "ni'hao'ma"])
def test_partial_selection_learns_complete_personal_phrase(reading):
    store = UserLexiconStore()
    ime = TrilingualIME('zh', store)
    type_keys(ime, reading)
    assert ime.select_candidate(ime.candidates_page.index('你好')) == IMEAction(commit_text='你好')
    assert ime.composing_display == 'ma'
    assert ime.input_key('space') == IMEAction(commit_text='吗')
    assert store.lookup('nihaoma')[0][0] == '你好吗'
    assert store.stats()['user_count'] == 3


def test_raw_enter_breaks_the_partial_learning_chain():
    store = UserLexiconStore()
    ime = TrilingualIME('zh', store)
    type_keys(ime, 'nihaoma')
    ime.select_candidate(ime.candidates_page.index('你好'))
    assert ime.input_key('enter') == IMEAction(commit_text='ma')
    type_keys(ime, 'hao')
    assert ime.input_key('space') == IMEAction(commit_text='好')
    assert store.stats()['user_count'] == 2
    assert not store.lookup('nihaohao')


@pytest.mark.parametrize('mode,reading,expected', [('zh', 'nihao', '你好'), ('ja', 'nihongo', '日本語')])
def test_enter_keeps_mode_and_raw_case_and_space_converts(mode, reading, expected):
    ime = TrilingualIME(mode)
    assert ime.input_key('enter') == IMEAction()
    type_keys(ime, 'we')
    assert ime.input_key('enter') == IMEAction(commit_text='we')
    type_keys(ime, ['shift', *'quest'])
    assert ime._buffer == 'Quest'
    assert not ime.shift
    assert ime.input_key('enter') == IMEAction(commit_text='Quest')
    ime.caps = True
    type_keys(ime, 'vr')
    assert ime.input_key('enter') == IMEAction(commit_text='VR')
    assert ime.mode == mode
    assert ime.page_index == 0 and ime.candidates == ()
    type_keys(ime, reading)
    assert ime.input_key('space') == IMEAction(commit_text=expected)
    assert ime.input_key('enter') == IMEAction()
    assert TrilingualIME('en').input_key('enter') == IMEAction()


def test_http_routes_and_live_reader():
    from ui.app import app

    client = app.test_client()
    store = UserLexiconStore()
    prefix = '/api/vr/lexicon'
    stats = client.get(prefix + '/stats')
    assert stats.status_code == 200
    assert stats.json == {'total': 0, 'sogou_count': 0, 'user_count': 0, 'path': str(store.path)}
    response = client.post(prefix + '/import', data={'file': (BytesIO(make_scel()), 'words.scel')})
    assert response.status_code == 200
    assert response.json['imported'] == 3
    response = client.post(prefix + '/import', data={'file': (BytesIO('甘兰'.encode('gb18030')), 'words.txt')})
    assert response.status_code == 200
    assert response.json['sogou_count'] == 4
    response = client.post(prefix + '/import', json={'text': '虚拟家园', 'filename': 'words.txt'})
    assert response.status_code == 200
    assert response.json['sogou_count'] == 5
    assert store.lookup('xnjy')[0][0] == '虚拟家园'
    assert client.post(prefix + '/import', data={'file': (BytesIO(b'bad'), 'bad.scel')}).status_code == 400
    assert client.post(prefix + '/import', json=['invalid']).status_code == 400
    assert client.post(prefix + '/clear', json={'source': []}).status_code == 400
    store.record_usage('女孩', 'nvhai')
    response = client.post(prefix + '/clear', json={'source': 'sogou'})
    assert response.status_code == 200
    assert response.json['user_count'] == 1
    assert client.post(prefix + '/clear').json['total'] == 0
    assert store.lookup('nvhai') == []


def test_http_rejects_oversize_upload(monkeypatch):
    from ui import app as web

    monkeypatch.setattr(web, '_VR_LEXICON_MAX_FILE_SIZE', 1024)
    client = web.app.test_client()
    for size in (1025, 75_000):
        response = client.post('/api/vr/lexicon/import', data={'file': (BytesIO(bytes(size)), 'big.scel')})
        assert response.status_code == 413
        assert response.json['success'] is False


def make_qpyd(magic=b'\x30\0\0\0'):
    word = '重阳'.encode('utf-16le')
    pinyin = b"chong'yang"
    index = pack('<BBfI', len(pinyin), len(word), 1, 10)
    header = bytearray(0x60)
    header[:4] = magic
    header[0x38:0x3C] = pack('<I', len(header))
    header[0x44:0x48] = pack('<I', 1)
    return bytes(header) + zlib.compress(index + pinyin + word)


def make_bdict():
    head = b'bipt' + bytes(0x350 - 4)
    indexed = pack('<HH4B', 2, 87, 11, 29, 5, 13) + '你好'.encode('utf-16le')
    reading, word = 'chong yang'.encode('utf-16le'), '重阳'.encode('utf-16le')
    explicit = pack('<HHHH', len(reading) // 2, 56, 0, len(word) // 2) + reading + word
    return head + indexed + explicit


def make_ms_dat(magic=b'mschxudp', *, legacy=False):
    pinyin = "chong'yang\0".encode('utf-16le')
    word = '重阳\0'.encode('utf-16le')
    size = 8 if legacy else 16
    record = pack('<HHHBB', size, size, size + len(pinyin), 8, 6) + bytes(size - 8) + pinyin + word
    header = bytearray(0x40)
    header[:len(magic)] = magic
    offset = 0x0C if legacy else 0x10
    header[offset:offset + 16] = pack('<IIII', 0x40, 0x44, 0x44 + len(record), 1)
    return bytes(header) + bytes(4) + record


def make_sgpu():
    word = '重阳'.encode('utf-16le')
    record = pack('<H7xHHHH', 60, 4, 111, 382, 12) + pack('<H', len(word)) + word
    header = bytearray(0x50)
    header[:4] = b'SGPU'
    header[0x10:0x14] = pack('<I', 0x54 + len(record))
    header[0x38:0x50] = pack('<6I', 0x50, 4, 1, 0x54, len(record), len(record))
    return bytes(header) + bytes(4) + record


def make_zip(files):
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize('raw,filename,format_name,reading,word,count', [
    (make_scel(), 'renamed.txt', 'sogou_scel', 'nihao', '你好', 3),
    (make_scel(), 'words.qcel', 'qq_qcel', 'nihao', '你好', 3),
    (b'\x40\x15\0\0QCS\x01' + make_scel()[8:], '', 'qq_qcel', 'nihao', '你好', 3),
    (make_qpyd(), 'renamed.scel', 'qq_qpyd', 'chongyang', '重阳', 1),
    (make_qpyd(b'\x40\x15\0\0'), '', 'qq_qpyd', 'chongyang', '重阳', 1),
    (make_qpyd(b'\x44\x47\x41\x44'), '', 'qq_qpyd', 'chongyang', '重阳', 1),
    (make_bdict(), 'renamed.json', 'baidu_bdict', 'nihao', '你好', 2),
    (make_ms_dat(), '', 'ms_pinyin_dat', 'chongyang', '重阳', 1),
    (make_ms_dat(legacy=True), '', 'ms_pinyin_dat', 'chongyang', '重阳', 1),
    (make_ms_dat(b'proto'), '', 'ms_pinyin_dat', 'chongyang', '重阳', 1),
    (make_sgpu(), 'renamed', 'sogou_bin', 'chongyang', '重阳', 1),
    (b'SGPU' + '重阳\tchong yang\t60\n'.encode('utf-16le'), '', 'sogou_bin', 'chongyang', '重阳', 1),
    (b'SGPU' + '重阳\0中午\0'.encode('utf-16le'), '', 'sogou_bin', 'chongyang', '重阳', 2),
])
def test_binary_format_detection(raw, filename, format_name, reading, word, count):
    store = UserLexiconStore()
    result = store.import_bytes(raw, filename)
    assert result['format'] == format_name
    assert result['imported'] == count
    assert store.lookup(reading, allow_initials=False, allow_prefix=False)[0][0] == word


@pytest.mark.parametrize('raw', [
    b'SGPU' + b'\0' * 32 + '你好'.encode('utf-16le'),
    b'SGPU' + '你好\n'.encode('utf-16le') + b'\0\x01\x80\x81',
    bytes(range(256)) * 3,
    b'\0\x81garbage\0' + '你好'.encode(),
    make_sgpu()[:-1],
])
def test_reject_encrypted_or_garbage_backup(raw):
    store = UserLexiconStore()
    with pytest.raises(ValueError, match='[Ee]ncrypted or unsupported binary'):
        store.import_bytes(raw, 'backup.bin')
    assert store.stats()['total'] == 0


@pytest.mark.parametrize('raw', [make_qpyd()[:-2], make_bdict()[:-1], make_ms_dat()[:-1]])
def test_truncated_binary_import_is_atomic(raw):
    store = UserLexiconStore()
    with pytest.raises(ValueError):
        store.import_bytes(raw)
    assert store.stats()['total'] == 0


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig', 'utf-16', 'utf-16be', 'utf-16le', 'gb18030'])
def test_rime_header_and_multisyllable_tab_fields(encoding):
    raw = """# Rime dictionary
---
name: 中文
version: "1"
sort: by_weight
use_preset_vocabulary: true
columns:
  - text
  - code
  - weight
不应导入
...
今天中午\tjin tian zhong wu\t100
你好\tni3 hao3\t80
""".encode(encoding)
    store = UserLexiconStore()
    assert store.import_bytes(raw, 'renamed')['format'] == 'rime_yaml'
    assert store.stats()['total'] == 2
    assert store.lookup('jtzw')[0][0] == '今天中午'
    assert store.lookup('nihao')[0][0] == '你好'


@pytest.mark.parametrize('content,filename', [
    ('"今天中午","jin tian zhong wu",100', 'words.csv'),
    ('今天中午\tjin tian zhong wu\t100', 'words.tsv'),
    ('[Dictionary]\n今天中午=jin tian zhong wu', 'words.ini'),
    ("'jin'tian'zhong'wu 今天中午", 'words'),
    ('jin tian zhong wu 今天中午', 'words'),
    ('今天中午 jin tian zhong wu', 'words'),
    ('今天中午', 'words.dat'),
])
def test_text_layouts(content, filename):
    store = UserLexiconStore()
    assert store.import_bytes(content.encode(), filename)['format'] == 'text'
    assert store.lookup('jtzw')[0][0] == '今天中午'


@pytest.mark.parametrize('value', [
    ['今天', {'word': '今天中午', 'pinyin': 'jin1 tian1 zhong1 wu3', 'freq': 100}],
    {'今天中午': {'pinyin': 'jin tian zhong wu', 'freq': 100}},
    {'今天中午': 'jin tian zhong wu'},
    {'今天中午': 100},
    {'jin tian zhong wu': '今天中午'},
    {'entries': [{'text': '今天中午'}, {'phrase': '你好', 'freq': '42'}]},
])
def test_json_dictionary_shapes(value):
    store = UserLexiconStore()
    assert store.import_bytes(json.dumps(value).encode(), 'renamed')['format'] == 'json'
    assert store.lookup('jtzw')[0][0] == '今天中午'


def test_zip_recursive_import_deduplicates_and_reports_skips():
    raw = make_zip({
        'subdir/': b'',
        '__MACOSX/metadata': '忽略'.encode(),
        'subdir/one': '你好,ni hao,30'.encode(),
        'two.scel': make_scel(),
        'nested': make_zip({'dict': '["中午"]'.encode(), 'unknown': b'\0\xff\x80'}),
    })
    store = UserLexiconStore()
    assert store.import_bytes(raw, 'renamed') == {
        'format': 'zip', 'imported': 4, 'total': 4, 'sogou_count': 4, 'user_count': 0,
        'skipped_files': ['nested/unknown'],
    }
    assert store.lookup('zhongwu')[0][0] == '中午'


def test_zip_bomb_guards_and_no_partial_import(monkeypatch):
    store = UserLexiconStore()
    raw = make_zip({f'empty{i}': b'' for i in range(101)})
    with pytest.raises(ValueError, match='100 files'):
        store.import_bytes(raw)
    monkeypatch.setattr(user_lexicon, '_MAX_EXPANDED_BYTES', 1024)
    raw = make_zip({'one': '你好'.encode(), 'nested': make_zip({'bomb': bytes(1024)})})
    with pytest.raises(ValueError, match='64 MB'):
        store.import_bytes(raw)
    assert store.stats()['total'] == 0


def test_bigram_v1_reload_prediction_and_clear(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(user_lexicon, 'time', lambda: now)
    path = tmp_path / 'v1.json'
    path.write_text(json.dumps({
        'version': 1, 'word': '今天中午', 'pinyin': 'jintianzhongwu', 'initials': 'jtzw',
        'initial_order': [0], 'source': 'u', 'base_freq': [1], 'usage': {},
    }), encoding='utf-8')
    writer, reader = UserLexiconStore(path), UserLexiconStore(path)
    assert reader.predict_next('今天') == ['中午']
    public = tmp_path / 'public'
    public.mkdir()
    (public / 'zh-cn.txt').write_text('今天\n今天早上\n今天中午\n', encoding='utf-8')
    writer.record_bigram('今天', '中午')
    now += 90 * 86400
    writer.record_bigram('今天', '晚上')
    writer.record_bigram('mixed', '词语')
    writer.record_bigram('今天', '晚' * 9)
    writer.record_usage('今天下午')
    assert reader.predict_next('今天', limit=3) == ['晚上', '中午', '下午']
    assert reader.predict_next('今天', limit=4) == ['晚上', '中午', '下午', '早上']
    assert reader.predict_next('今天', limit=0) == []
    snapshot = json.loads(path.read_bytes())
    assert snapshot['version'] == 1
    assert snapshot['bigrams'] == {'今天': [['晚上', 1, now], ['中午', 1, now - 90 * 86400]]}
    writer.clear('sogou')
    assert reader.predict_next('今天')[0] == '晚上'
    writer.clear('user')
    assert set(reader.predict_next('今天')) == {'中午', '早上'}
    writer.record_bigram('今天', '晚上')
    writer.clear()
    assert 'bigrams' not in json.loads(path.read_bytes())


def test_bigram_concurrent_write_and_pruning(monkeypatch):
    monkeypatch.setattr(user_lexicon, '_MAX_BIGRAM_PREVIOUS', 1)
    monkeypatch.setattr(user_lexicon, '_MAX_BIGRAM_NEXT', 1)
    first, second = UserLexiconStore(), UserLexiconStore()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.record_bigram, '今天', '晚上') for store in (first, second)]
        for future in futures:
            future.result()
    second.record_bigram('今天', '中午')
    second.record_bigram('明天', '中午')
    assert first.predict_next('今天') == ['晚上']
    assert first.predict_next('明天') == []
    assert json.loads(first.path.read_bytes())['bigrams']['今天'][0][:2] == ['晚上', 2]


@pytest.mark.parametrize('raw,filename,format_name', [
    (make_qpyd(), 'upload.custom', 'qq_qpyd'),
    ('["今天中午"]'.encode(), 'upload', 'json'),
    (make_zip({'words': '今天中午'.encode(), 'garbage': b'\x00\x80'}), 'upload.custom', 'zip'),
    (b'SGPU\0\0\xff', 'upload.custom', None),
])
def test_http_universal_lexicon_upload(raw, filename, format_name):
    from ui.app import app

    response = app.test_client().post('/api/vr/lexicon/import', data={'file': (BytesIO(raw), filename)})
    if format_name is None:
        assert response.status_code == 400
        assert 'encrypted or unsupported binary' in response.json['message'].lower()
        assert response.json['success'] is False
    else:
        assert response.status_code == 200
        assert response.json['format'] == format_name
        assert response.json['imported'] == 1
        if format_name == 'zip':
            assert response.json['skipped_files'] == ['garbage']


def test_web_import_picker_allows_arbitrary_extensions_and_has_localized_feedback():
    from ui.app import app

    class LexiconInput(HTMLParser):
        attrs = None

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == 'input' and values.get('id') == 'vr-lexicon-file':
                self.attrs = values

    client = app.test_client()
    page = client.get('/')
    assert page.status_code == 200
    picker = LexiconInput()
    picker.feed(page.get_data(as_text=True))
    assert picker.attrs
    assert picker.attrs['type'] == 'file'
    assert 'accept' not in picker.attrs
    translations = client.get('/static/js/i18n.js')
    assert translations.status_code == 200
    lines = translations.get_data(as_text=True).splitlines()
    imported = [line for line in lines if "'vrLexicon.imported':" in line]
    assert len(imported) == 4
    assert all('{count}' in line and '{format}' in line for line in imported)
