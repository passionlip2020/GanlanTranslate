"""Build the VR IME lexicons from local dictionaries with the project Python."""

import ctypes
import gzip
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import jaconv
import jieba
from pykakasi.kanji import Kanwa
from pykakasi.properties import Configurations
from pypinyin import Style, lazy_pinyin, pinyin
from pypinyin.constants import PINYIN_DICT


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vr_overlay" / "data"
HAN = re.compile(r"[\u3400-\u9fff]{1,6}")
PINYIN = re.compile("[a-z]+")
KANA = re.compile(r"[ぁ-ゖー]+")
COMMON_CHARACTERS = (
    "你我他的是了在有不好去来看说吗呢吧啊这那就想要玩也和都很会"
)
CONVERSATIONAL_ZH = """
你好 谢谢 中国 什么 怎么 为什么 我们 可惜 可以 没事 不客气 大家 新宿 涩谷
我想 去玩 没关系 对不起 不好意思 早上好 晚上好 晚安 再见 你们 他们
是不是 怎么样 有没有 好久不见 我知道 不知道 玩游戏 去哪里 没问题 好的
虚拟现实 虚拟形象 头像 朋友 好友 世界 房间 麦克风 手柄 传送 联机 全身追踪
"""

# In reading order, with the preferred output first for each reading.
CONVERSATIONAL_JA = """
にほんご 日本語
にほん 日本
ありがとう ありがとう 有難う
ありがとうございます ありがとうございます 有難うございます
こんにちは こんにちは
こんにちわ こんにちは
こんばんは こんばんは 今晩は
こんばんわ こんばんは
おはよう おはよう お早う
おはようございます おはようございます
おやすみ おやすみ お休み
おやすみなさい おやすみなさい
よろしく よろしく 宜しく
よろしくおねがいします よろしくお願いします 宜しくお願いします
はじめまして はじめまして 初めまして
ひさしぶり 久しぶり
おひさしぶりです お久しぶりです
さようなら さようなら
またね またね
おつかれさま お疲れ様 お疲れさま
おかえり おかえり お帰り
ただいま ただいま
いただきます いただきます 頂きます
よいおとしを 良いお年を
あけましておめでとう 明けましておめでとう
かわいい かわいい 可愛い カワイイ
ほんとう 本当 ほんとう
たのしい 楽しい
げんき 元気
しんじゅく 新宿
しぶや 渋谷
とうきょう 東京
おおさか 大阪
きょうと 京都
あきはばら 秋葉原
ともだち 友達 友だち
あそぶ 遊ぶ
わかる 分かる わかる
わかった 分かった わかった
わからない 分からない わからない
すみません すみません 済みません
ごめん ごめん 御免
ごめんなさい ごめんなさい
だいじょうぶ 大丈夫
もちろん もちろん 勿論
おねがい お願い
わたし 私
わたしたち 私たち
ぼく 僕
おれ 俺
あなた あなた 貴方
きみ 君
かれ 彼
かのじょ 彼女
みんな みんな 皆
きょう 今日
あした 明日
きのう 昨日
いま 今
なまえ 名前
せんせい 先生
がくせい 学生
しごと 仕事
がっこう 学校
じかん 時間
いく 行く
くる 来る
かえる 帰る
みる 見る
きく 聞く
はなす 話す
よむ 読む
かく 書く
たべる 食べる
のむ 飲む
ねる 寝る
おきる 起きる
まつ 待つ
つくる 作る
つかう 使う
おもう 思う
しる 知る
はい はい
いいえ いいえ
なに 何
どこ どこ
だれ 誰
いつ いつ
どうして どうして
すき 好き
きらい 嫌い
うれしい 嬉しい
かなしい 悲しい
おもしろい 面白い
むずかしい 難しい
やさしい 優しい 易しい
おいしい おいしい 美味しい
すごい すごい 凄い
あたらしい 新しい
おおきい 大きい
ちいさい 小さい
はやい 早い 速い
おそい 遅い
さむい 寒い
あつい 暑い 熱い
つめたい 冷たい
こーひー コーヒー
げーむ ゲーム
わーるど ワールド
あばたー アバター
ふれんど フレンド
ふれんどしんせい フレンド申請
ぶいあーるちゃっと VRChat ＶＲチャット
ぶいちゃ VRChat ＶＲチャット
ぼいすちゃっと ボイスチャット
ぼいす ボイス
まいく マイク
みゅーと ミュート
とらっきんぐ トラッキング
ふるとら フルトラ
へっどせっと ヘッドセット
こんとろーらー コントローラー
いんすたんす インスタンス
ぱぶりっく パブリック
ぷらいべーと プライベート
ぽーたる ポータル
ほーむ ホーム
ほらー ホラー
いべんと イベント
ろぐいん ログイン
ろぐあうと ログアウト
すくりーんしょっと スクリーンショット
かめら カメラ
りくえすと リクエスト
ぶろっく ブロック
さーばー サーバー
あっぷでーと アップデート
あにめ アニメ
まんが 漫画 マンガ
あいす アイス
てれび テレビ
びーる ビール
うぉっか ウォッカ
かんけい 関係
まっちゃ 抹茶
ぱそこん パソコン
すまほ スマホ
えいご 英語
ちゅうごくご 中国語
せかい 世界
へや 部屋
こえ 声
しゃしん 写真
しんせい 申請
あんない 案内
はいしん 配信
つうわ 通話
せつぞく 接続
しょうたい 招待
まちあわせ 待ち合わせ
"""


def simplified_mapper():
    """Use the Windows offline Simplified Chinese mapping during generation."""
    convert = ctypes.WinDLL("kernel32", use_last_error=True).LCMapStringEx
    convert.argtypes = [
        ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_wchar_p, ctypes.c_int,
        ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_ssize_t,
    ]
    convert.restype = ctypes.c_int
    flag = 0x02000000  # LCMAP_SIMPLIFIED_CHINESE

    def simplify(text):
        result = ctypes.create_unicode_buffer(len(text) + 1)
        length = convert("zh-CN", flag, text, len(text), result, len(result), None, None, 0)
        if not length:
            raise ctypes.WinError(ctypes.get_last_error())
        return result[:length]

    return simplify


def read_zh_frequencies(simplify):
    singles = Counter()
    phrases = Counter()
    with (Path(jieba.__file__).parent / "dict.txt").open(encoding="utf-8") as source:
        for line in source:
            word, frequency, *_ = line.split()
            if not HAN.fullmatch(word):
                continue
            word = simplify(word)
            frequency = int(frequency)
            if len(word) == 1:
                singles[word] += frequency
            else:
                phrases[word] += frequency
                singles.update({char: frequency for char in word})

    for word in CONVERSATIONAL_ZH.split():
        phrases[word] = max(phrases[word], 30_000)
    hot_words = (ROOT / "hot_words" / "zh-cn.txt").read_text(encoding="utf-8-sig")
    for line in hot_words.splitlines():
        word = line.strip()
        if HAN.fullmatch(word):
            scores = singles if len(word) == 1 else phrases
            scores[simplify(word)] += 1_000_000
    return singles, phrases


def build_zh():
    simplify = simplified_mapper()
    single_freq, phrase_freq = read_zh_frequencies(simplify)
    characters = set(single_freq)
    for codepoint in PINYIN_DICT:
        char = chr(codepoint)
        if HAN.fullmatch(char) and simplify(char) == char:
            characters.add(char)

    # IDs encode rank. Costs retain corpus frequency for sentence segmentation.
    single = defaultdict(list)
    full = defaultdict(list)
    initials = defaultdict(list)
    words, costs, boundaries = [], [], []
    preferred = {
        char: len(COMMON_CHARACTERS) - index
        for index, char in enumerate(COMMON_CHARACTERS)
    }

    def add(word, frequency, syllables):
        word_id = len(words)
        words.append(word)
        costs.append(round(10 * math.log(50_000_000 / max(frequency, 1))))
        offset = 0
        mask = 0
        for syllable in syllables[:-1]:
            offset += len(syllable)
            mask |= 1 << offset
        boundaries.append(mask)
        return word_id

    ranked_chars = sorted(
        characters, key=lambda char: (-preferred.get(char, 0), -single_freq[char], char)
    )
    ranked_phrases = sorted(phrase_freq, key=lambda word: (-phrase_freq[word], word))
    num_phrases = 0
    for char in ranked_chars[:7_200]:
        readings = pinyin(char, style=Style.NORMAL, heteronym=True, errors="ignore")
        keys = [key for key in (readings[0] if readings else []) if PINYIN.fullmatch(key)]
        if keys:
            char_id = add(char, single_freq[char], ())
            for key in dict.fromkeys(keys):
                single[key].append(char_id)
    num_chars = len(words)

    for word in ranked_phrases:
        syllables = lazy_pinyin(word, style=Style.NORMAL, errors="ignore")
        if len(syllables) != len(word) or not all(map(PINYIN.fullmatch, syllables)):
            continue
        word_id = add(word, phrase_freq[word], syllables)
        full["".join(syllables)].append(word_id)
        initials["".join(key[0] for key in syllables)].append(word_id)
        if word == "涩谷":  # Also accept the Japanese place name in romaji.
            alias_id = add(word, phrase_freq[word], ("shi", "bu", "ya"))
            full["shibuya"].append(alias_id)
            initials["sby"].append(alias_id)
        num_phrases += 1
        if num_phrases == 27_000:
            break

    print(f"Chinese entries: {num_chars:,} characters, {num_phrases:,} phrases")
    return [words, costs, boundaries, single, full, initials]


def build_ja():
    # The kana dictionaries identify supported kana. Kanwa stores trusted local
    # package data as a pickle and provides surface forms with their readings.
    kana_keys = set()
    for name in (Configurations.jisyo_hepburn_hira, Configurations.jisyo_hepburn):
        with Path(Configurations.dictpath(name)).open("rb") as source:
            kana_keys.update(pickle.load(source))

    result = {}
    for line in CONVERSATIONAL_JA.strip().splitlines():
        reading, *surfaces = line.split()
        result[reading] = surfaces

    counts = Counter()
    for entries in Kanwa()._jisyo_table.values():
        for surface, readings in entries.items():
            if not 1 <= len(surface) <= 5:
                continue
            kanji_count = sum("\u4e00" <= char <= "\u9fff" for char in surface)
            if not kanji_count:
                continue
            for reading, context in readings:
                reading = jaconv.kata2hira(reading)
                if (context is None and 1 <= len(reading) <= 8 and KANA.fullmatch(reading)
                        and all(char in kana_keys or char == "ー" for char in reading)):
                    counts[reading, surface] += 1

    # Curated conversation entries take precedence. Prefer compact dictionary
    # forms with corroborating readings when filling in the general vocabulary.
    ranked = sorted(counts, key=lambda item: (-counts[item], len(item[1]), item))
    added = 0
    for reading, surface in ranked:
        bucket = result.setdefault(reading, [])
        if len(bucket) < 16 and surface not in bucket:
            bucket.append(surface)
            added += 1
            if added == 30_000:
                break
    print(f"Japanese entries: {len(result):,} readings, {sum(map(len, result.values())):,} candidates")
    return result


def write_lexicon(filename, lexicon):
    path = DATA / filename
    payload = json.dumps(lexicon, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    path.write_bytes(gzip.compress(payload.encode("utf-8"), compresslevel=9, mtime=0))
    start = perf_counter()
    json.loads(gzip.decompress(path.read_bytes()))
    elapsed = (perf_counter() - start) * 1000
    print(f"{path.name}: {path.stat().st_size / 1024:.1f} KiB, {elapsed:.1f} ms to read and parse")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    write_lexicon("zh_pinyin_lexicon.json.gz", build_zh())
    write_lexicon("ja_kana_lexicon.json.gz", build_ja())
