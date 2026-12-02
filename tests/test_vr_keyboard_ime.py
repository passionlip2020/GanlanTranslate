"""Stage A VR keyboard tests. The runtime uses the checked-in lexicons."""

from pathlib import Path
from statistics import median
from time import perf_counter

import pytest

from vr_overlay import keyboard_ime
from vr_overlay.keyboard_ime import IMEAction, TrilingualIME
from vr_overlay.user_lexicon import UserLexiconStore


@pytest.fixture(autouse=True)
def isolated_user_lexicon(monkeypatch, tmp_path):
    monkeypatch.setenv('GANLAN_PERSISTENT_DATA_DIR', str(tmp_path))


def type_keys(ime, text):
    for char in text:
        assert ime.input_key(char) == IMEAction()


def all_candidates(ime):
    candidates = []
    for _ in range(ime.page_count):
        candidates.extend(ime.candidates_page)
        ime.next_page()
    while ime.page_index:
        ime.prev_page()
    return candidates


def test_english_shift_caps_and_draft_actions(monkeypatch):
    clock = iter((1.0, 2.0, 2.1, 3.0, 4.0, 4.5))
    monkeypatch.setattr(keyboard_ime, "monotonic", lambda: next(clock))
    ime = TrilingualIME()
    assert ime.mode == "en"
    assert ime.input_key("a") == IMEAction(commit_text="a")
    ime.toggle_shift()
    assert ime.shift and not ime.caps
    assert ime.input_key("b") == IMEAction(commit_text="B")
    assert not ime.shift
    assert ime.input_key("c") == IMEAction(commit_text="c")

    ime.toggle_shift()
    ime.toggle_shift()
    assert ime.caps and not ime.shift
    assert ime.input_key("d") == IMEAction(commit_text="D")
    assert ime.input_key("e") == IMEAction(commit_text="E")
    ime.toggle_shift()
    assert not ime.caps
    assert ime.input_key("f") == IMEAction(commit_text="f")
    ime.toggle_shift()
    ime.toggle_shift()
    assert not ime.caps and not ime.shift

    assert ime.input_key("space") == IMEAction(commit_text=" ")
    assert ime.input_key("Backspace") == IMEAction(backspace_draft=1)
    assert ime.input_key("\b") == IMEAction(backspace_draft=1)
    assert ime.input_key("Clear") == IMEAction(clear_draft=True)
    assert ime.input_key("Confirm") == IMEAction(confirm_draft=True)
    assert ime.input_key("Undo") == IMEAction(undo_draft=True)
    assert ime.input_key("unsupported") == IMEAction()
    assert ime.composing_display == ""
    assert ime.total_candidates == ime.page_count == ime.page_index == 0


def test_symbols_and_shifted_punctuation():
    ime = TrilingualIME()
    assert ime.input_key("!") == IMEAction(commit_text="!")
    ime.toggle_shift()
    assert ime.input_key("/") == IMEAction(commit_text="?")
    assert ime.input_key("q") == IMEAction(commit_text="q")
    ime.toggle_symbols()
    assert ime.symbol_page
    for key in ("@", "1", "+", "[", "☀"):
        assert ime.input_key(key) == IMEAction(commit_text=key)
    ime.cycle_mode()
    assert not ime.symbol_page
    type_keys(ime, "ni")
    ime.toggle_symbols()
    assert ime.composing_display == ""
    assert ime.input_key("v") == IMEAction(commit_text="v")
    assert ime.input_key(",") == IMEAction(commit_text="，")
    ime.toggle_symbols()
    type_keys(ime, "v")
    assert ime.composing_display == "ü"


@pytest.mark.parametrize(
    "pinyin,expected",
    [
        ("ni", "你"), ("wo", "我"), ("ta", "他"), ("de", "的"), ("shi", "是"),
        ("le", "了"), ("zai", "在"), ("you", "有"), ("bu", "不"), ("hao", "好"),
        ("qu", "去"), ("lai", "来"), ("kan", "看"), ("shuo", "说"), ("ma", "吗"),
        ("ne", "呢"), ("ba", "吧"), ("a", "啊"),
        ("nihao", "你好"), ("xiexie", "谢谢"), ("zhongguo", "中国"),
        ("shenme", "什么"), ("zenme", "怎么"), ("weishenme", "为什么"),
        ("women", "我们"), ("kexi", "可惜"), ("keyi", "可以"), ("meishi", "没事"),
        ("bukeqi", "不客气"), ("dajia", "大家"), ("xinsu", "新宿"), ("shibuya", "涩谷"),
        ("nh", "你好"), ("xx", "谢谢"), ("wsm", "为什么"), ("zm", "怎么"),
        ("bkq", "不客气"), ("ms", "没事"), ("dj", "大家"), ("sm", "什么"),
        ("nih", "你好"), ("beij", "北京"), ("xi'an", "西安"),
        ("touxian", "头显"), ("gaimo", "改模"), ("xianyu", "闲鱼"),
        ("momo", "摸摸"), ("zhongwenba", "中文吧"), ("huanchu", "幻触"),
        ("quanzhui", "全追"), ("wuyanshi", "无言势"), ("qifeng", "戚风"),
        ("donggu", "动骨"), ("haoyoujia", "好友加"),
        ("tx", "头显"), ("gm", "改模"), ("hyj", "好友加"),
    ],
)
def test_chinese_lookup(pinyin, expected):
    ime = TrilingualIME("zh")
    type_keys(ime, pinyin)
    assert ime.candidates_page[0] == expected
    assert ime.input_key(" ") == IMEAction(commit_text=expected)
    assert ime.composing_display == ""


def test_chinese_dp_combines_multiple_dictionary_entries():
    ime = TrilingualIME("zh")
    lexicon = keyboard_ime._load_lexicon("zh")
    assert "woxiangquwan" not in lexicon.full
    type_keys(ime, "woxiangquwan")
    assert ime.candidates_page[0] == "我想去玩"
    assert ime.input_key("Space") == IMEAction(commit_text="我想去玩")


@pytest.mark.parametrize("pinyin", ["nihaoma", "ni'hao'ma"])
def test_chinese_partial_selection_keeps_remainder(pinyin):
    ime = TrilingualIME("zh")
    type_keys(ime, pinyin)
    assert ime.candidates_page[0] == "你好吗"
    assert ime.select_candidate(ime.candidates_page.index("你好")) == IMEAction(commit_text="你好")
    assert ime.composing_display == "ma"
    assert ime.page_index == 0
    assert ime.candidates_page[0] == "吗"
    assert ime.input_key("Space") == IMEAction(commit_text="吗")


def test_chinese_umlaut_and_apostrophe_boundaries():
    ime = TrilingualIME("zh")
    type_keys(ime, "nv")
    assert ime.composing_display == "nü"
    assert ime.candidates_page[0] == "女"
    assert ime.input_key("Backspace") == IMEAction()
    assert ime.composing_display == "n"
    type_keys(ime, "ü")
    assert ime.candidates_page[0] == "女"
    ime.clear_composing()
    type_keys(ime, "xi'an")
    assert "先" not in all_candidates(ime)


@pytest.mark.parametrize(
    "mode,keys,punctuation",
    [("zh", "nihao", "，。？！"), ("ja", "nihongo", "、。？！")],
)
def test_composition_punctuation_backspace_and_confirmation(mode, keys, punctuation):
    ime = TrilingualIME(mode)
    for key, expected in zip(",.?!", punctuation):
        assert ime.input_key(key) == IMEAction(commit_text=expected)
    type_keys(ime, keys)
    assert ime.input_key("Backspace") == IMEAction()
    type_keys(ime, keys[-1])
    top = ime.candidates_page[0]
    assert ime.input_key(",") == IMEAction(commit_text=top + punctuation[0])
    assert ime.composing_display == ""
    assert ime.input_key("Backspace") == IMEAction(backspace_draft=1)
    assert ime.input_key("Space") == IMEAction(commit_text=" ")
    type_keys(ime, keys)
    assert ime.input_key("Confirm") == IMEAction(commit_text=top, confirm_draft=True)
    assert ime.composing_display == ""
    type_keys(ime, keys)
    assert ime.input_key("Clear") == IMEAction(clear_draft=True)
    assert not ime.candidates_page


@pytest.mark.parametrize("mode,keys", [("zh", "shi"), ("ja", "kyou")])
def test_page_navigation_selection_and_deduplication(mode, keys):
    ime = TrilingualIME(mode, use_user_lexicon=False)
    type_keys(ime, keys)
    first = ime.candidates_page
    assert len(first) == 9
    assert ime.total_candidates > 9
    ime.prev_page()
    assert ime.page_index == 0
    ime.next_page()
    assert ime.page_index == 1
    assert ime.candidates_page != first
    selected = ime.candidates_page[0]
    assert ime.select_candidate(-1) == IMEAction()
    assert ime.select_candidate(9) == IMEAction()
    assert ime.select_candidate(0) == IMEAction(commit_text=selected)
    assert ime.composing_display == ""
    assert ime.page_index == 0
    assert ime.input_key("Enter") == IMEAction()
    assert ime.select_candidate(0) == IMEAction()

    type_keys(ime, keys)
    candidates = all_candidates(ime)
    assert len(candidates) == len(set(candidates)) == ime.total_candidates
    assert candidates[:9] == first
    for _ in range(ime.page_count + 1):
        ime.next_page()
    assert ime.page_index == ime.page_count - 1
    assert 1 <= len(ime.candidates_page) <= 9
    assert ime.input_key("Space") == IMEAction(commit_text=first[0])


@pytest.mark.parametrize(
    "romaji,hira",
    [
        ("aiueo", "あいうえお"), ("kakisuseko", "かきすせこ"),
        ("shijichitsu", "しじちつ"), ("sizititu", "しじてぃつ"),
        ("sya syu syo", "しゃしゅしょ"), ("tya tyu tyo", "ちゃちゅちょ"),
        ("zya zyu zyo", "じゃじゅじょ"), ("kyu gyu nyu hyu byu pyu myu ryu", "きゅぎゅにゅひゅびゅぴゅみゅりゅ"),
        ("gakkou", "がっこう"), ("kitte", "きって"), ("massugu", "まっすぐ"),
        ("kippu", "きっぷ"), ("maccha", "まっちゃ"), ("matcha", "まっちゃ"),
        ("konnichiha", "こんにちは"), ("kanpai", "かんぱい"),
        ("n'ya", "んや"), ("nna", "んな"), ("onna", "おんな"), ("nn", "ん"),
        ("la xi lu xe lo", "ぁぃぅぇぉ"), ("ltsu xtu ltu xtsu", "っっっっ"),
        ("lya xyu lyo", "ゃゅょ"), ("xwa xka xke", "ゎゕゖ"),
        ("fa fi fe fo", "ふぁふぃふぇふぉ"), ("ti di wi we wo who", "てぃでぃうぃうぇをうぉ"),
        ("va vi vu ve vo", "ゔぁゔぃゔゔぇゔぉ"), ("tsa tsi tse tso", "つぁつぃつぇつぉ"),
        ("she je che", "しぇじぇちぇ"), ("koーhiー", "こーひー"),
        ("tōkyō", "とうきょう"), ("tomodati", "ともだち"), ("wokka", "うぉっか"),
    ],
)
def test_japanese_romaji_display(romaji, hira):
    ime = TrilingualIME("ja")
    type_keys(ime, romaji.replace(" ", ""))
    assert ime.composing_display == hira


@pytest.mark.parametrize(
    "romaji,expected",
    [
        ("nihongo", "日本語"), ("arigatou", "ありがとう"), ("konnichiha", "こんにちは"),
        ("konnitiha", "こんにちは"), ("konnichiwa", "こんにちは"), ("yoroshiku", "よろしく"),
        ("kawaii", "かわいい"), ("hontou", "本当"), ("tanoshii", "楽しい"), ("genki", "元気"),
        ("shinjuku", "新宿"), ("toukyou", "東京"), ("tomodachi", "友達"),
        ("tomodati", "友達"), ("asobu", "遊ぶ"), ("wakaru", "分かる"),
        ("sumimasen", "すみません"), ("gomen", "ごめん"), ("watashi", "私"),
        ("kyou", "今日"), ("ashita", "明日"), ("ima", "今"), ("namae", "名前"),
        ("sensei", "先生"), ("koーhiー", "コーヒー"), ("geーmu", "ゲーム"), ("waーrudo", "ワールド"),
        ("abataー", "アバター"), ("furendo", "フレンド"), ("buiaーruchatto", "VRChat"),
        ("wokka", "ウォッカ"), ("matcha", "抹茶"), ("kankei", "関係"),
        ("n", "ん"), ("nn", "ん"), ("n'", "ん"),
    ],
)
def test_japanese_candidates_and_space(romaji, expected):
    ime = TrilingualIME("ja")
    type_keys(ime, romaji)
    assert ime.candidates_page[0] == expected
    assert ime.input_key(" ") == IMEAction(commit_text=expected)


def test_japanese_katakana_and_alternative_candidates():
    ime = TrilingualIME("ja")
    type_keys(ime, "kawaii")
    assert {"かわいい", "可愛い", "カワイイ"} <= set(ime.candidates_page)
    ime.clear_composing()
    type_keys(ime, "nihongo")
    assert ime.candidates_page == ["日本語", "にほんご", "ニホンゴ"]
    ime.toggle_ja_kana()
    assert ime.ja_katakana
    assert ime.composing_display == "ニホンゴ"
    assert ime.candidates_page[0] == "ニホンゴ"
    assert ime.input_key("Space") == IMEAction(commit_text="ニホンゴ")
    type_keys(ime, "n")
    assert ime.select_candidate(0) == IMEAction(commit_text="ン")
    ime.toggle_ja_kana()
    type_keys(ime, "ti")
    candidates = all_candidates(ime)
    assert {"てぃ", "ティ", "ち", "チ"} <= set(candidates)
    ime.clear_composing()
    type_keys(ime, "wo")
    assert {"を", "ヲ", "ウォ"} <= set(all_candidates(ime))


def test_japanese_backspace_edits_original_romaji_or_kana():
    ime = TrilingualIME("ja")
    type_keys(ime, "shi")
    assert ime.composing_display == "し"
    assert ime.input_key("Backspace") == IMEAction()
    assert ime.composing_display == "sh"
    type_keys(ime, "a")
    assert ime.composing_display == "しゃ"
    type_keys(ime, "カ")
    assert ime.composing_display == "しゃか"
    assert ime.input_key("Backspace") == IMEAction()
    assert ime.composing_display == "しゃ"


def test_mode_cycles_and_clears_composition():
    ime = TrilingualIME()
    ime.cycle_mode()
    assert ime.mode == "zh"
    type_keys(ime, "shi")
    ime.next_page()
    ime.set_mode("zh")
    assert ime.composing_display == "shi"
    assert ime.page_index == 1
    ime.cycle_mode()
    assert ime.mode == "ja"
    assert ime.composing_display == ""
    assert ime.page_index == ime.total_candidates == 0
    type_keys(ime, "ni")
    ime.cycle_mode()
    assert ime.mode == "en"
    assert ime.composing_display == ""
    assert ime.input_key("x") == IMEAction(commit_text="x")
    with pytest.raises(ValueError, match="Unsupported IME mode"):
        ime.set_mode("fr")


def test_lexicons_load_lazily_and_from_frozen_bundle(monkeypatch):
    load = keyboard_ime._load_lexicon
    load.cache_clear()
    root = Path(keyboard_ime.__file__).resolve().parents[1]
    monkeypatch.setattr(keyboard_ime.sys, "_MEIPASS", str(root), raising=False)
    monkeypatch.setattr(keyboard_ime, "__file__", str(root / "nonexistent" / "keyboard_ime.py"))
    try:
        ime = TrilingualIME()
        ime.input_key("a")
        ime.set_mode("zh")
        type_keys(ime, "ni")
        assert load.cache_info().currsize == 0
        assert ime.candidates_page[0] == "你"
        assert load.cache_info().currsize == 1
        ime.set_mode("ja")
        type_keys(ime, "nihongo")
        assert ime.candidates_page[0] == "日本語"
        assert load.cache_info().currsize == 2
    finally:
        load.cache_clear()


def test_lexicon_size_and_load_latency():
    data = Path(keyboard_ime.__file__).with_name("data")
    for mode, filename, minimum, maximum in (
        ("zh", "zh_pinyin_lexicon.json.gz", 200, 600),
        ("ja", "ja_kana_lexicon.json.gz", 100, 400),
    ):
        assert minimum * 1024 <= (data / filename).stat().st_size <= maximum * 1024
        keyboard_ime._load_lexicon.cache_clear()
        start = perf_counter()
        keyboard_ime._load_lexicon(mode)
        assert perf_counter() - start < 0.5


@pytest.mark.parametrize(
    "mode,keys",
    [("zh", "s"), ("zh", "nihaoma"), ("zh", "woxiangquwan"), ("zh", "wsm"), ("ja", "nihongo")],
)
def test_candidate_query_latency(mode, keys):
    keyboard_ime._load_lexicon(mode)
    durations = []
    for _ in range(9):
        ime = TrilingualIME(mode)
        type_keys(ime, keys)
        start = perf_counter()
        assert ime.candidates_page
        durations.append(perf_counter() - start)
    assert median(durations) < 0.015


@pytest.mark.parametrize("reading,word", [
    ("nihsp", "你好"), ("nihso", "你好"), ("mihao", "你好"), ("njhao", "你好"),
    ("zhobgwen", "中文"), ("jintisn", "今天"), ("jintiab", "今天"), ("hintian", "今天"),
    ("zhognwen", "中文"), ("nhiao", "你好"), ("tain", "天"), ("laing", "两"), ("suho", "说"),
    ("niihao", "你好"), ("jjintian", "今天"), ("zhomgwen", "中文"), ("zongwen", "中文"),
])
def test_typo_correction_and_toggle(reading, word):
    ime = TrilingualIME("zh", use_user_lexicon=False, pinyin_correction=False)
    type_keys(ime, reading)
    exact = ime.all_candidates
    assert word not in exact
    ime.set_pinyin_correction(True)
    assert word in ime.candidates_page
    if reading == "mihao":
        assert ime.candidates_page[0] == exact[0] == "米好"
    ime.set_pinyin_correction(False)
    assert ime.all_candidates == exact
    ime.set_pinyin_correction(True)
    assert ime.select_candidate(ime.candidates_page.index(word)) == IMEAction(commit_text=word)
    assert ime.composing_display == ""


def test_builtin_prefix_completions_are_cost_ranked():
    lexicon = keyboard_ime._PinyinLexicon(
        ["低频", "高频"], [90, 20], [0, 0], {"di": [0], "gao": [1]},
        {"gong": [0], "guang": [1]}, {})
    assert [candidate.text for candidate in lexicon.candidates("g", pinyin_correction=False)] == [
        "高频", "低频",
    ]


@pytest.mark.parametrize("reading,words", [("jintianzh", ("今天中午", "今天真")), ("woxiangk", ("我想看",))])
def test_partial_tail_completions(reading, words):
    ime = TrilingualIME("zh", pinyin_correction=False)
    type_keys(ime, reading)
    assert set(words) <= set(ime.candidates_page)
    assert ime.select_candidate(ime.candidates_page.index(words[0])) == IMEAction(commit_text=words[0])
    assert not ime.composing_display


def test_typo_learning_keeps_the_corrected_reading(tmp_path):
    store = UserLexiconStore(tmp_path / "lexicon.json")
    ime = TrilingualIME("zh", user_lexicon=store)
    type_keys(ime, "nihsp")
    assert ime.input_key("Space") == IMEAction(commit_text="你好")
    assert store.lookup("nihao")[0][0] == "你好"
    ime.set_pinyin_correction(False)
    type_keys(ime, "nihsp")
    assert "你好" not in ime.all_candidates


def test_next_word_predictions_merge_and_chain(tmp_path):
    store = UserLexiconStore(tmp_path / "lexicon.json")
    store.import_bytes("你放心\tni fang xin\t10\n".encode(), "personal.txt")
    store.record_bigram("你", "可以")
    store.record_bigram("可以", "继续")
    ime = TrilingualIME("zh", user_lexicon=store)
    type_keys(ime, "ni")
    assert ime.input_key("Space") == IMEAction(commit_text="你")
    assert ime.is_predicting and ime.all_candidates[0] == "可以"
    assert {"放心", "好"} <= set(ime.all_candidates)
    assert len(ime.all_candidates) == len(set(ime.all_candidates)) <= 12
    assert all(candidate.consumed == 0 for candidate in ime._candidates())
    assert ime.select_candidate_index(0, expected_text="过期") == IMEAction()
    assert ime.select_candidate_index(0, expected_text="可以") == IMEAction(commit_text="可以")
    assert ime.is_predicting and ime.all_candidates[0] == "继续"
    assert ime.select_candidate_index(0) == IMEAction(commit_text="继续")
    assert UserLexiconStore(store.path).predict_next("可以")[0] == "继续"
    assert dict((word, count) for word, count, _ in store._snapshot.bigrams["你"])["可以"] == 2


@pytest.mark.parametrize("key,expected", [
    ("Space", IMEAction(commit_text=" ")), ("Enter", IMEAction()), ("Confirm", IMEAction(confirm_draft=True)),
    ("Backspace", IMEAction(backspace_draft=1)), ("Clear", IMEAction(clear_draft=True)),
    ("Undo", IMEAction(undo_draft=True)), ("x", IMEAction()),
    *((key, IMEAction(commit_text=key)) for key in "0123456789-="),
])
def test_ordinary_keys_never_accept_predictions(key, expected):
    ime = TrilingualIME("zh", use_user_lexicon=False)
    type_keys(ime, "ni")
    assert ime.input_key("Space") == IMEAction(commit_text="你")
    assert ime.is_predicting
    assert ime.input_key(key) == expected
    assert not ime.is_predicting
    if key in ("Clear", "Undo"):
        assert not ime._last_committed_word


@pytest.mark.parametrize("mode,reading", [("zh", "shi"), ("ja", "kyou")])
def test_number_selection_and_page_navigation(mode, reading):
    ime = TrilingualIME(mode, use_user_lexicon=False)
    type_keys(ime, reading)
    first = ime.candidates_page
    assert ime.input_key("0") == IMEAction()
    assert ime.input_key("=") == IMEAction()
    assert ime.page_index == 1
    second = ime.candidates_page
    assert ime.input_key("-") == IMEAction()
    assert ime.candidates_page == first
    assert ime.input_key("9") == IMEAction(commit_text=first[8])
    type_keys(ime, reading)
    assert ime.input_key("=") == IMEAction()
    assert ime.input_key("1") == IMEAction(commit_text=second[0])


@pytest.mark.parametrize("symbol", ["-", "="])
def test_page_keys_commit_literal_symbol_when_there_is_only_one_page(symbol):
    ime = TrilingualIME("ja")
    type_keys(ime, "nihongo")
    assert ime.page_count == 1
    assert ime.input_key(symbol) == IMEAction(commit_text="日本語" + symbol)


@pytest.mark.parametrize("mode", ["en", "zh", "ja"])
def test_shift_number_row(mode):
    ime = TrilingualIME(mode, use_user_lexicon=False)
    symbols = ("!" if mode == "en" else "！") + '@#$%^&*()_+~'
    for key, symbol in zip("1234567890-=\x60", symbols):
        ime.toggle_shift()
        assert ime.input_key(key) == IMEAction(commit_text=symbol)
        assert not ime.shift
        assert ime.input_key(key) == IMEAction(commit_text=key)
    if mode != "en":
        type_keys(ime, "ni" if mode == "zh" else "nihongo")
        top = ime.candidates_page[0]
        ime.toggle_shift()
        assert ime.input_key("1") == IMEAction(commit_text=top + "！")
        assert not ime.shift and not ime.composing_display


@pytest.mark.parametrize("reading", [
    "nihsp", "zhognwen", "jintiab", "mihao", "jintianzh", "nihxyzabc", "zazazazazazazazazazazaza",
])
def test_uncached_correction_latency(reading):
    keyboard_ime._load_lexicon("zh")
    durations = [[] for _ in reading]
    for _ in range(11):
        ime = TrilingualIME("zh", use_user_lexicon=False)
        for char, timings in zip(reading, durations):
            ime.input_key(char)
            start = perf_counter()
            ime.all_candidates
            timings.append(perf_counter() - start)
    assert max(map(median, durations)) < 0.005
