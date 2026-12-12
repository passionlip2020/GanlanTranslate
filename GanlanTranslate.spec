# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import copy_metadata

# 打包：.venv\Scripts\python.exe scripts\build_dev_exe.py
# 不要输出到 dist\（那里是旧的打包目录，不要动）。安装包再用 installer\build.py 生成。

# Conda-based Windows venvs keep Python extension DLL dependencies here.
base_prefix = Path(sys.base_prefix)
conda_bin = base_prefix / 'Library' / 'bin'
if sys.platform == 'win32' and (base_prefix / 'conda-meta').is_dir() and conda_bin.is_dir():
    os.environ['PATH'] = str(conda_bin) + os.pathsep + os.environ.get('PATH', '')

project = Path(SPECPATH)
sys.path.insert(0, str(project))
from scripts.build_dev_exe import PRESERVED_PATHS
from local_asr.model_manager import prefetch_llama_cpp_vulkan_for_pyinstaller_bundle, qwen_llama_bundle_dir

dist_app = Path(DISTPATH) / 'GanlanTranslate'
if any((dist_app / relative).exists() for relative in PRESERVED_PATHS):
    raise SystemExit('Legacy user data found in the build output. Use scripts/build_dev_exe.py to preserve it.')

prefetch_llama_cpp_vulkan_for_pyinstaller_bundle()
llama_dir = qwen_llama_bundle_dir()
llama_dest = str(llama_dir.relative_to(project))
qwen_vendor = project / 'local_asr/vendor/qwen_asr_gguf'
datas = [
    ('icon.ico', '.'), ('hot_words', 'hot_words'), ('terminology', 'terminology'),
    ('ui/templates', 'ui/templates'), ('ui/static', 'ui/static'),
    ('GANLAN_LOCAL_ASR_BUILD', '.'),
    ('local_asr/models/silero_vad/silero_vad_16k_op15.onnx', 'local_asr/models/silero_vad'),
    (str(llama_dir / 'release-tag.txt'), llama_dest),
]
# The vendor adapter also imports by filesystem package name in frozen builds.
datas += [
    (str(source), str(source.parent.relative_to(project)))
    for source in qwen_vendor.rglob('*.py')
]
binaries = [(str(dll), llama_dest) for dll in sorted(llama_dir.glob('*.dll'))]
binaries += collect_dynamic_libs('_soundfile_data')
hiddenimports = ['dashscope', 'dashscope.audio.asr', 'dashscope.audio.qwen_omni', 'dashscope.audio.qwen_omni.omni_realtime', 'flask', 'flask_cors', 'pythonosc', 'pyaudio', 'fast_langdetect', 'googletrans', 'aiohttp', 'dotenv', 'main', 'openai', 'pykakasi', 'httpx', 'websockets', 'pypinyin', 'jieba', 'fancify_text', 'arabic_reshaper', 'bidi', 'bidi.algorithm', 'panel_app', 'panel_launcher', 'log_buffer', 'single_instance', 'qt_ui', 'qt_ui.main_window', 'qt_ui.window_frame', 'qt_ui.tray', 'PySide6', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineCore', 'PySide6.QtWebChannel', 'shiboken6', 'webview', 'onnxruntime', 'onnxruntime.capi', 'presets', 'vrchat_detector', 'PIL', 'speech_recognizers.custom_openai_speech_recognizer', 'requests', 'vr_bridge', 'spatial_translation', 'others_pipeline', 'speaker_id', 'ui_locale', 'word_settings', 'terminology_manager', 'language_detectors.fasttext_detector', 'fasttext']
datas += collect_data_files('pykakasi')
datas += collect_data_files('pypinyin')
datas += collect_data_files('soundcard', includes=['mediafoundation.py.h'])
datas += collect_data_files('fast_langdetect')   # 自带的 lid.176.ftz（他人多语言检测用）
vr_ocr_datas, vr_ocr_binaries, vr_ocr_imports = collect_all('rapidocr')
hiddenimports += ['self_correction', 'self_confirm', 'self_dictation', 'shared.draft_edit', 'vr_overlay.user_lexicon', 'vr_overlay.local_ocr', 'desktop_snip', 'qt_ui.snip_overlay', 'cv2', 'shapely', 'pyclipper'] + vr_ocr_imports
hiddenimports += collect_submodules('webview.platforms')
hiddenimports += collect_submodules('streaming_translation')
hiddenimports += collect_submodules('local_asr')
hiddenimports += ['local_translation', 'local_translation.model_manager',
                  'local_translation.engine', 'streaming_translation.api.local_llm']
hiddenimports += collect_submodules('gguf')
hiddenimports += [
    'speech_recognizers.local_speech_recognizer', 'kaldi_native_fbank', 'audio_preprocess',
    'sentencepiece', 'soundfile', 'huggingface_hub', 'socksio', 'gguf', 'pydub', 'audioop',
]
datas += copy_metadata('huggingface-hub')
# 插件（plugins\*.zip）只能 import 打进包里的模块：插件管理本身，加上插件常用、程序自己没用到的标准库
hiddenimports += ['personalization', 'log_tools', 'plugin_manager', 'zipimport', 'csv', 'sqlite3', 'urllib.request', 'urllib.parse', 'http.client',
                  'html', 'html.parser', 'xml.etree.ElementTree', 'difflib', 'textwrap', 'unicodedata', 'statistics',
                  'decimal', 'fractions', 'calendar', 'zoneinfo', 'uuid', 'hashlib', 'hmac', 'secrets', 'pathlib',
                  'dataclasses', 'enum', 'string', 'random', 'shlex', 'pprint', 'webbrowser']

# PySide6 不要 collect_all（会把整个 Qt 打进来，600MB+）；PyInstaller 自带的 hook 只带用到的模块，
# QtWebEngineProcess.exe 和资源由 hook-PySide6.QtWebEngineCore 处理。


a = Analysis(
    ['run_ui.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['runtime_hook_local_asr.py'],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='GanlanTranslate',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    # 无控制台：以前带控制台时，点控制台的 × 会把整个程序杀掉（不进托盘）；日志在网页里看
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['icon.ico'],
)
# ---- VR 附属程序：单独一个无控制台的 GanlanTranslateVR.exe，和主程序放同一个目录 ----
vr_a = Analysis(
    ['run_vr.py'],
    pathex=[],
    binaries=collect_dynamic_libs('openvr') + collect_dynamic_libs('onnxruntime') + vr_ocr_binaries,
    datas=[('vr_overlay/icon.png', 'vr_overlay'), ('vr_overlay/input', 'vr_overlay/input'),
           ('hot_words/zh-cn.txt', 'hot_words')]
          + [(str(source), str(source.parent.relative_to(project)))
             for source in (project / 'vr_overlay/data').rglob('*')
             if source.is_file() and source.name != 'user_lexicon.json']
          + vr_ocr_datas + collect_data_files('pypinyin'),
    hiddenimports=['vr_overlay', 'vr_overlay.main', 'vr_overlay.render', 'vr_overlay.hud_art', 'vr_overlay.link',
                   'vr_overlay.settings', 'vr_overlay.strings', 'vr_overlay.d3d_texture', 'vr_overlay.unified_overlay',
                   'vr_overlay.keyboard_ime', 'vr_overlay.keyboard_render', 'vr_overlay.keyboard_overlay',
                   'vr_overlay.user_lexicon',
                   'vr_overlay.spatial_capture', 'vr_overlay.spatial_input', 'vr_overlay.spatial_overlay',
                   'vr_overlay.spatial_probe', 'vr_overlay.local_ocr', 'ui_locale', 'shared.draft_edit', 'resource_path', 'pypinyin',
                   'numpy', 'PIL', 'onnxruntime', 'cv2', 'shapely', 'pyclipper'] + vr_ocr_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['runtime_hook_std.py'],
    excludes=['PySide6', 'shiboken6', 'tkinter', 'webview'],
    noarchive=False,
    optimize=0,
)
vr_pyz = PYZ(vr_a.pure)
vr_exe = EXE(
    vr_pyz,
    vr_a.scripts,
    [],
    exclude_binaries=True,
    name='GanlanTranslateVR',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['vr_icon.ico'],   # 附属程序用自己的图标（绿色小人）
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    vr_exe,
    vr_a.binaries,
    vr_a.datas,
    strip=False,
    upx=True,
    upx_exclude=['llama.dll', 'ggml*.dll', 'libomp*.dll', 'vulkan*.dll', 'libsndfile*.dll'],
    name='GanlanTranslate',
)
