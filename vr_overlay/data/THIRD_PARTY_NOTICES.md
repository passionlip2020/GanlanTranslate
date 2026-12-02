# Third-Party Lexicon Data Notices (`vr_overlay/data/`)

The compressed VR keyboard IME lexicons (`zh_pinyin_lexicon.json.gz` and `ja_kana_lexicon.json.gz`) are built offline via `scripts/build_vr_keyboard_lexicon.py` from the following open-source projects:

- **jieba** (Chinese word frequency & segmentation dictionary) — MIT License (`https://github.com/fxsjy/jieba`)
- **pinyin-data** / **pypinyin** (Chinese Pinyin readings) — MIT License (`https://github.com/mozillazg/pinyin-data`)
- **pykakasi** (Japanese Kana/Kanji conversion data derived from KAKASI / SKK-JISYO) — GPL-3.0 (`https://pypi.org/project/pykakasi/`)

Please retain these notices when redistributing the prebuilt lexicon archives, or regenerate them locally using `scripts/build_vr_keyboard_lexicon.py`.
