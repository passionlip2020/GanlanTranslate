"""
Web UI for VRChat Translator
提供配置管理和服务控制的Web界面
"""
import asyncio
import base64
import binascii
from concurrent.futures import CancelledError as FutureCancelled, TimeoutError as FutureTimeout
from contextlib import nullcontext
import ctypes
import ipaddress
import json
import threading
import time
import logging
import math
from ctypes import wintypes
from io import BytesIO
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit
from flask import Flask, Request, render_template, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
import sys
import os

# 添加父目录到路径以导入config和main
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from log_buffer import install as _install_log_buffer
    _install_log_buffer()
except Exception:
    pass
import config
from resource_path import get_persistent_data_path
from spatial_translation import (
    MAX_IMAGE_BODY_BYTES, MAX_JPEG_BYTES, OCR_PROBE_TEXT, REQUEST_TIMEOUT,
    SpatialError, SpatialTranslationRuntime, spatial_ocr_provider, spatial_target_language,
)
from self_correction import MODES as SELF_CORRECTION_MODES
from local_translation import model_manager as local_translation_models
import self_confirm
from audio_runtime_guard import hold_portaudio
from text_processor import canonicalize_output_language, sanitize_text_fancy_style
from udp_port_check import (
    get_non_vrchat_udp_port_occupants,
    get_vrchat_udp_port_occupants,
)
from vrcx_context_bridge import (
    build_console_script,
    get_status as get_vrcx_bridge_status,
    store_payload as store_vrcx_context_payload,
)
try:
    from local_asr import (
        LOCAL_ASR_DISPLAY_NAMES,
        LOCAL_ASR_ENGINES,
        get_local_asr_features,
        is_local_asr_build_enabled,
        is_local_asr_ui_enabled,
    )
    from local_asr.model_manager import get_download_status, get_engine_status, start_model_download
except ImportError:  # pragma: no cover
    LOCAL_ASR_ENGINES = ()
    LOCAL_ASR_DISPLAY_NAMES = {}

    def get_local_asr_features():
        return {
            'local_asr_build_enabled': False,
            'local_asr_ui_enabled': False,
            'engines': {},
        }

    def is_local_asr_build_enabled():
        return False

    def is_local_asr_ui_enabled():
        return False

    def download_silero():
        raise RuntimeError('Local ASR unavailable')

    def is_silero_cached():
        return False

    def download_local_asr_model(*args, **kwargs):
        raise RuntimeError('Local ASR unavailable')

    def get_engine_status(*args, **kwargs):
        raise RuntimeError('Local ASR unavailable')
from resource_path import get_resource_path

# 版本号：网页页脚和「详情」页显示，和 installer.nsi 的 APP_VERSION 保持一致
APP_VERSION = '1.1.3'
# 「软件信息」页的链接（1.1.2）
GITHUB_REPO_URL = 'https://github.com/ganlanqwq/GanlanTranslate'
GITHUB_RELEASES_URL = GITHUB_REPO_URL + '/releases/latest'

# 配置Flask使用正确的模板和静态文件路径
template_folder = get_resource_path('ui/templates')
static_folder = get_resource_path('ui/static')

_VR_LEXICON_MAX_FILE_SIZE = 32 * 1024 * 1024


class _AppRequest(Request):
    @property
    def max_content_length(self):
        if self.path == '/api/vr/lexicon/import':
            # Leave space for multipart headers and require an independent file limit.
            return _VR_LEXICON_MAX_FILE_SIZE + 64 * 1024
        return super().max_content_length


app = Flask(__name__, 
            template_folder=template_folder,
            static_folder=static_folder)
app.request_class = _AppRequest
CORS(app, resources={r'^/(?!api/(?:vr/spatial-translate|spatial-ocr-provider)$).*': {}})


@app.after_request
def _no_cache_static(response):
    """静态资源禁用缓存，避免升级后浏览器使用旧 JS/CSS。"""
    try:
        if request.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
            response.headers['Pragma'] = 'no-cache'
            response.headers['Expires'] = '0'
    except Exception:
        pass
    return response

VALID_LLM_TRANSLATION_FORMALITY = ('low', 'medium', 'high')
VALID_LLM_TRANSLATION_STYLE = ('standard', 'light')
DEFAULT_LLM_TRANSLATION_FORMALITY = 'medium'
DEFAULT_LLM_TRANSLATION_STYLE = 'standard'

def _sanitize_llm_translation_formality(value: Optional[str]) -> str:
    normalized = str(value or DEFAULT_LLM_TRANSLATION_FORMALITY).strip().lower()
    if normalized not in VALID_LLM_TRANSLATION_FORMALITY:
        return DEFAULT_LLM_TRANSLATION_FORMALITY
    return normalized


def _sanitize_llm_translation_style(value: Optional[str]) -> str:
    normalized = str(value or DEFAULT_LLM_TRANSLATION_STYLE).strip().lower()
    if normalized not in VALID_LLM_TRANSLATION_STYLE:
        return DEFAULT_LLM_TRANSLATION_STYLE
    return normalized


# 禁用Flask的请求日志
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# 全局状态
service_status = {
    'lifecycle': 'stopped',
    'running': False,
    'recognition_active': False,
    'backend': config.PREFERRED_ASR_BACKEND
}
service_status_lock = threading.RLock()
_service_control_lock = threading.Lock()
_startup_toggles_pending = False
_startup_keys_changed = False
_shutting_down = False

service_thread: Optional[threading.Thread] = None
service_loop: Optional[asyncio.AbstractEventLoop] = None
stop_event: Optional[asyncio.Event] = None


class _ProbeSnapshot:
    """Coalesce slow probes while allowing concurrent HTTP requests to return."""

    def __init__(self, lifetime):
        self.lifetime = lifetime
        self._condition = threading.Condition()
        self._busy = False
        self._closed = False
        self._snapshot = None

    def read(self, key, probe):
        with self._condition:
            entry = self._snapshot
            same_key = entry is not None and entry[0] == key
            if same_key and (self._busy or time.monotonic() - entry[1] < self.lifetime):
                return entry[2]
            if self._busy or self._closed:
                return None
            self._busy = True
        try:
            result = probe()
            with self._condition:
                self._snapshot = (key, time.monotonic(), result)
            return result
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.wait_for(lambda: not self._busy)
            self._snapshot = None


_input_devices_probe = _ProbeSnapshot(1.0)
_vrchat_mic_probe = _ProbeSnapshot(3.0)


def _snapshot_service_status() -> dict:
    with service_status_lock:
        return dict(service_status)


def _set_service_status(
    *,
    lifecycle: Optional[str] = None,
    recognition_active: Optional[bool] = None,
    backend: Optional[str] = None,
) -> dict:
    with service_status_lock:
        if lifecycle is not None:
            service_status['lifecycle'] = lifecycle
            service_status['running'] = lifecycle == 'running'
            if lifecycle != 'running' and recognition_active is None:
                service_status['recognition_active'] = False
        if recognition_active is not None:
            service_status['recognition_active'] = bool(recognition_active)
        if backend is not None:
            service_status['backend'] = backend
        return dict(service_status)


def _get_service_lifecycle() -> str:
    with service_status_lock:
        return str(service_status.get('lifecycle') or 'stopped')


def _is_service_active() -> bool:
    return _get_service_lifecycle() in {'starting', 'running', 'stopping'}


RUNTIME_CREDENTIAL_FIELDS = {
    'dashscope': 'DASHSCOPE_API_KEY',
    'llm': 'LLM_API_KEY',
    'screen_ocr': 'SCREEN_OCR_API_KEY',
}


def update_runtime_credentials(api_keys: Optional[dict], *, notify=True) -> None:
    """Update browser-managed credentials in process memory only."""
    if not isinstance(api_keys, dict):
        return
    with _config_write_lock:
        for field_name, config_attr in RUNTIME_CREDENTIAL_FIELDS.items():
            if field_name in api_keys:
                setattr(config, config_attr, str(api_keys[field_name] or '').strip())
        if notify:
            spatial_runtime.invalidate()


def _snapshot_runtime_config() -> dict:
    """Capture mutable process configuration for transactional updates."""
    return {
        name: value
        for name, value in vars(config).items()
        if name.isupper()
    }


def _restore_runtime_config(snapshot: dict) -> None:
    for name, value in snapshot.items():
        setattr(config, name, value)
    try:
        from app_state import get_smart_selector
        from streaming_translation import config_from_module
        get_smart_selector().reload_config(config_from_module(config))
    except Exception:
        # Rollback of the authoritative config must not be masked by an
        # optional runtime consumer that has not been initialized yet.
        pass


def _get_feature_flags() -> dict:
    return get_local_asr_features()


def _local_asr_config_dict() -> dict:
    _, selected_engine = config.resolve_asr_model(config.selected_asr_models()[0])
    return {
        'engine': selected_engine or config.LOCAL_ASR_ENGINE,
        'incremental_asr': getattr(config, 'LOCAL_INCREMENTAL_ASR', True),
        'interim_interval': getattr(config, 'LOCAL_INTERIM_INTERVAL', 2.0),
    }


def _vad_config_dict() -> dict:
    return {
        'enabled': bool(getattr(config, 'VAD_ENABLED', True)),
        'mode': getattr(config, 'LOCAL_VAD_MODE', 'silero'),
        'threshold': getattr(config, 'LOCAL_VAD_THRESHOLD', 0.50),
        'min_speech_duration': getattr(config, 'LOCAL_VAD_MIN_SPEECH_DURATION', 1.0),
        'max_speech_duration': getattr(config, 'LOCAL_VAD_MAX_SPEECH_DURATION', 30.0),
        'silence_duration': getattr(config, 'LOCAL_VAD_SILENCE_DURATION', 0.8),
        'pre_speech_duration': getattr(config, 'LOCAL_VAD_PRE_SPEECH_DURATION', 0.35),
    }


def _osc_udp_port() -> int:
    """与游戏接收 OSC 的端口一致，用于占用检测；优先使用 OSC_SEND_TARGET_PORT。"""
    try:
        p = int(
            getattr(config, "OSC_SEND_TARGET_PORT", None)
            or getattr(config, "OSC_SERVER_PORT", 9000)
            or 9000
        )
        return max(1, min(65535, p))
    except (TypeError, ValueError):
        return 9000


def _osc_udp_port_status_payload() -> dict:
    """本机 OSC 目标 UDP 端口占用情况（供独立检测接口与启动前校验）。"""
    port = _osc_udp_port()
    if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
        return {
            "osc_udp_port": port,
            "udp_port_conflicts": [],
            "port_clear": True,
            "skipped_due_to_compat_mode": True,
            "vrchat_udp_port_occupants": [],
            "vrchat_osc_listening": True,
        }
    conflicts = get_non_vrchat_udp_port_occupants(port)
    vrchat_occupants = get_vrchat_udp_port_occupants(port)
    return {
        "osc_udp_port": port,
        "udp_port_conflicts": conflicts,
        "port_clear": len(conflicts) == 0,
        "skipped_due_to_compat_mode": False,
        "vrchat_udp_port_occupants": vrchat_occupants,
        "vrchat_osc_listening": len(vrchat_occupants) > 0,
    }


def _vrchat_osc_warning_payload(udp_status: Optional[dict] = None) -> dict:
    """VRChat 未监听 OSC 目标 UDP 端口时返回非阻断启动提示。"""
    if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
        return {
            'vrchat_osc_warning_message_id': None,
            'vrchat_osc_warning_message': '',
        }
    status = udp_status if udp_status is not None else _osc_udp_port_status_payload()
    if bool(status.get('vrchat_osc_listening', False)):
        return {
            'vrchat_osc_warning_message_id': None,
            'vrchat_osc_warning_message': '',
        }
    port = status.get('osc_udp_port', _osc_udp_port())
    return {
        'vrchat_osc_warning_message_id': 'msg.vrchatOscNotListeningWarning',
        'vrchat_osc_warning_message': (
            f'未检测到 VRChat 正在监听本机 UDP {port} 端口。'
            '您可能未启动游戏，或未开启 OSC 端口。'
            '如需开启，请在游戏轮盘菜单的 Options（选项）里的 OSC 中打开开关。'
        ),
        'vrchat_osc_listening': False,
        'osc_udp_port': port,
        'vrchat_udp_port_occupants': status.get('vrchat_udp_port_occupants', []),
    }


def _find_window_titles_containing(keyword: str) -> List[str]:
    """枚举顶层窗口标题，返回包含指定关键字的窗口标题。"""
    if os.name != 'nt' or not keyword:
        return []

    matches: List[str] = []
    seen = set()

    try:
        user32 = ctypes.windll.user32
        enum_windows_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @enum_windows_proc
        def _enum_proc(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True

            title_length = user32.GetWindowTextLengthW(hwnd)
            if title_length <= 0:
                return True

            buffer = ctypes.create_unicode_buffer(title_length + 1)
            user32.GetWindowTextW(hwnd, buffer, len(buffer))
            title = buffer.value.strip()
            if title and keyword in title and title not in seen:
                seen.add(title)
                matches.append(title)
            return True

        user32.EnumWindows(_enum_proc, 0)
    except Exception as exc:
        print(f'[UI] Failed to scan window titles for "{keyword}": {exc}')

    return matches


def _accelerator_window_warning_payload() -> dict:
    """检测是否存在标题含“加速器”的窗口，并返回前端提示所需字段。"""
    matched_titles = _find_window_titles_containing('加速器')
    detected = len(matched_titles) > 0
    return {
        'accelerator_window_detected': detected,
        'accelerator_window_titles': matched_titles,
        'accelerator_warning_message_id': (
            'msg.acceleratorProcessModeWarning' if detected else None
        ),
        'accelerator_warning_message': (
            '检测到疑似有加速器正在运行，如您在使用加速器，请确保加速器当前模式不是“进程模式”。'
            if detected else ''
        ),
    }


def _sanitize_preferred_backend(value: Optional[str]) -> str:
    return config.resolve_asr_model(value or config.PREFERRED_ASR_BACKEND)[0]


def get_config_dict():
    """获取当前配置"""
    self_model, others_model = config.selected_asr_models()
    return {
        **_toggle_status(config_only=True),
        'features': _get_feature_flags(),
        # 语音识别配置
        'asr': {
            'model': self_model,
            'preferred_backend': config.resolve_asr_model(self_model, international=False)[0],
            'qwen_audio3_model': getattr(
                config, 'QWEN_AUDIO3_ASR_MODEL', 'qwen-audio-3.1-asr-flash-streaming'
            ),
            'keepalive_interval': config.KEEPALIVE_INTERVAL,
            'enable_hot_words': config.ENABLE_HOT_WORDS,
            'use_international_endpoint': config.USE_INTERNATIONAL_ENDPOINT,
        },
        'custom_api': {
            'base_url': getattr(config, 'CUSTOM_API_BASE_URL', ''),
            'model': getattr(config, 'CUSTOM_API_MODEL', ''),
            'target_language': getattr(config, 'CUSTOM_API_TARGET_LANGUAGE', 'ja'),
            'timeout': getattr(config, 'CUSTOM_API_TIMEOUT', 30),
            'prompt': getattr(config, 'CUSTOM_API_PROMPT', ''),
            'audio_format': getattr(config, 'CUSTOM_API_AUDIO_FORMAT', 'wav'),
        },
        'vrchat_mic': {
            'sync_vrc_mic_state': bool(config.SYNC_VRC_MIC_STATE),
            'detection_enabled': bool(getattr(config, 'VRCHAT_MIC_DETECTION_ENABLED', True)),
            'user_open': getattr(config, 'VRCHAT_MIC_USER_OPEN', None),
        },
        'vad': _vad_config_dict(),
        # 翻译配置
        'translation': {
            'enable_translation': config.ENABLE_TRANSLATION,
            'self_correction_mode': config.SELF_CORRECTION_MODE,
            'self_confirm_before_send': config.SELF_CONFIRM_BEFORE_SEND,
            'self_asr_glossary_fix_enabled': config.SELF_ASR_GLOSSARY_FIX_ENABLED,
            'source_language': config.SOURCE_LANGUAGE,
            'target_language': config.TARGET_LANGUAGE,
            'secondary_target_language': getattr(config, 'SECONDARY_TARGET_LANGUAGE', None),
            'fallback_language': config.FALLBACK_LANGUAGE,
            'api_type': config.TRANSLATION_API_TYPE,
            'llm_base_url': getattr(
                config, 'LLM_BASE_URL', config.DEFAULT_LLM_BASE_URL
            ),
            'llm_model': getattr(
                config, 'LLM_MODEL', config.DEFAULT_LLM_MODEL
            ),
            'llm_translation_formality': _sanitize_llm_translation_formality(
                getattr(config, 'LLM_TRANSLATION_FORMALITY', DEFAULT_LLM_TRANSLATION_FORMALITY)
            ),
            'llm_translation_style': _sanitize_llm_translation_style(
                getattr(config, 'LLM_TRANSLATION_STYLE', DEFAULT_LLM_TRANSLATION_STYLE)
            ),
            'openai_compat_extra_body_json': getattr(
                config,
                'OPENAI_COMPAT_EXTRA_BODY_JSON',
                config.DEFAULT_LLM_EXTRA_BODY_JSON,
            ),
            'llm_parallel_fastest_mode': getattr(
                config, 'LLM_PARALLEL_FASTEST_MODE', 'off'
            ),
            'enable_llm_parallel_fastest': (
                getattr(config, 'LLM_PARALLEL_FASTEST_MODE', 'off')
                not in ('off', None, '')
            ),
            'show_partial_results': config.SHOW_PARTIAL_RESULTS,
            'enable_furigana': getattr(config, 'ENABLE_JA_FURIGANA', False),
            'enable_pinyin': getattr(config, 'ENABLE_ZH_PINYIN', False),
            'enable_arabic_reshaper': getattr(config, 'ENABLE_ARABIC_RESHAPER', True),
            'remove_trailing_period': getattr(config, 'REMOVE_TRAILING_PERIOD', False),
            'text_fancy_style': sanitize_text_fancy_style(
                getattr(config, 'TEXT_FANCY_STYLE', 'none')
            ),
            'enable_reverse_translation': _reverse_translation_enabled(),
            'show_original_and_lang_tag': getattr(config, 'SHOW_ORIGINAL_AND_LANG_TAG', True),
        },
        # 麦克风控制配置
        'mic_control': {
            'sync_vrc_mic_state': bool(config.SYNC_VRC_MIC_STATE),
            'enable_mic_control': bool(config.SYNC_VRC_MIC_STATE),
            'mute_delay_seconds': config.MUTE_DELAY_SECONDS,
            'mic_device_id': getattr(config, 'MIC_DEVICE_ID', None),
            'mic_auto_gain': config.MIC_AUTO_GAIN,
            'mic_gain_db': config.MIC_GAIN_DB,
            'enable_double_mute_clear': getattr(config, 'ENABLE_DOUBLE_MUTE_CLEAR', True),
        },
        # 语言检测器配置
        'language_detector': {
            'type': config.LANGUAGE_DETECTOR_TYPE,
        },
        'smart_target_language': {
            'primary_enabled': getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False),
            'secondary_enabled': getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False),
            'strategy': getattr(config, 'SMART_TARGET_LANGUAGE_STRATEGY', 'most_common'),
            'window_size': getattr(config, 'SMART_TARGET_LANGUAGE_WINDOW_SIZE', 10),
            'exclude_self_language': getattr(config, 'SMART_TARGET_LANGUAGE_EXCLUDE_SELF_LANGUAGE', True),
            'min_samples': getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 3),
        },
        'others_translation': {
            'enabled': bool(getattr(config, 'OTHERS_TRANSLATION_ENABLED', False)),
            'speaker_similarity': float(getattr(config, 'OTHERS_SPEAKER_SIMILARITY', 0.75)),
            'history_limit': int(getattr(config, 'OTHERS_HISTORY_LIMIT', 8)),
            'asr_model': others_model,
            'asr_backend': config.resolve_asr_model(others_model, international=False)[0] if others_model else '',
            'target_language': (
                canonicalize_output_language(
                    getattr(config, 'OTHERS_TARGET_LANGUAGE', '')
                )
                or canonicalize_output_language(getattr(config, 'TARGET_LANGUAGE', 'zh-CN'))
                or 'zh-CN'
            ),
        },
        'spatial': {
            **_spatial_payload(),
            'ocr_base_url': config.SCREEN_OCR_BASE_URL,
            'ocr_model': config.SCREEN_OCR_MODEL,
        },
        'api': {'mode': config.API_MODE},
        'panel': {
            'width': getattr(config, 'PANEL_WIDTH', 600),
            'desktop_snip_hotkey': str(getattr(config, 'DESKTOP_SNIP_HOTKEY', 'Alt+Shift+Q') or 'Alt+Shift+Q'),
        },
        'display': {
            'mode': _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop')),
        },
        'desktop_overlay_enabled': _desktop_overlay_enabled(),
        'vr_overlay_enabled': _vr_overlay_enabled(),
        # OSC配置
        'osc': {
            'server_ip': config.OSC_SERVER_IP,
            'server_port': config.OSC_SERVER_PORT,
            'client_ip': config.OSC_CLIENT_IP,
            'client_port': config.OSC_CLIENT_PORT,
            'send_target_port': int(getattr(config, 'OSC_SEND_TARGET_PORT', 9000)),
            'compat_mode': bool(getattr(config, 'OSC_COMPAT_MODE', False)),
            'compat_listen_port': int(getattr(config, 'OSC_COMPAT_LISTEN_PORT', 9001)),
            'bypass_udp_port_check': bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False)),
            'send_error_messages': bool(getattr(config, 'OSC_SEND_ERROR_MESSAGES', False)),
        },
        'local_asr': _local_asr_config_dict() if is_local_asr_ui_enabled() else None,
        'local_translation': _local_translation_config_dict(),
        'config_applied_at_ms': int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0),
        'backend_boot_ms': int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0),
    }


def _self_config_update():
    from app_state import get_state
    state = get_state()
    callback = state.recognition_callback if state is not None else None
    return callback.updating_config() if callback is not None else nullcontext()


_config_write_lock = threading.RLock()


def _reverse_translation_path():
    return Path(get_persistent_data_path('reverse_translation.json'))


def _load_reverse_translation_preference():
    try:
        data = json.loads(_reverse_translation_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    enabled = data.get('enabled') if isinstance(data, dict) else None
    return enabled if type(enabled) is bool else None


_saved_reverse_translation = _load_reverse_translation_preference()
if _saved_reverse_translation is not None:
    config.ENABLE_REVERSE_TRANSLATION = _saved_reverse_translation


def _reverse_translation_enabled():
    return bool(getattr(config, 'ENABLE_REVERSE_TRANSLATION', False))


def _save_reverse_translation_preference(enabled):
    from vr_overlay.settings import _replace_json

    global _saved_reverse_translation
    if enabled != _saved_reverse_translation:
        path = _reverse_translation_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace_json(path, {'enabled': enabled})
        _saved_reverse_translation = enabled


spatial_runtime = SpatialTranslationRuntime(_config_write_lock)


def _asr_settings_from_payload(data):
    self_model, others_model = config.PREFERRED_ASR_BACKEND, config.OTHERS_ASR_BACKEND
    asr = data.get('asr') or {}
    others = data.get('others_translation') or {}
    engine = (data.get('local_asr') or {}).get('engine') or data.get('LOCAL_ASR_ENGINE') or config.LOCAL_ASR_ENGINE
    legacy_self = data.get('ASR_MODEL', data.get('ASR_BACKEND', data.get('PREFERRED_ASR_BACKEND', self_model)))
    legacy_others = data.get('OTHERS_ASR_MODEL', data.get('OTHERS_ASR_BACKEND', others_model))
    self_model = asr.get('model', asr.get('preferred_backend', asr.get('asr_backend', legacy_self)))
    others_model = others.get('asr_model', others.get('asr_backend', legacy_others))
    return (
        config.normalize_asr_model(self_model, engine, allow_follow=True),
        config.normalize_asr_model(others_model, engine, allow_follow=True),
    )


def _mic_device_only(data):
    if not isinstance(data, dict) or data.keys() != {'mic_control'}:
        return False
    mic = data['mic_control']
    return isinstance(mic, dict) and mic.keys() == {'mic_device_id'}


def _valid_mic_device_id(value):
    # Device IDs are opaque and the selected endpoint may be unplugged.
    return value is None or (isinstance(value, str) and (
        value == '' or (bool(value.strip()) and not any(ord(char) < 32 for char in value))
    ))


def _notify_mic_device_change(state):
    loop = getattr(state, 'main_loop', None)
    wake = getattr(state, 'mic_device_changed', None)
    if loop is not None and wake is not None and not loop.is_closed():
        try:
            loop.call_soon_threadsafe(wake.set)
        except RuntimeError:
            if not loop.is_closed():
                raise


def update_config(config_data):
    """Apply settings and keep the running ASR lanes on their existing sessions on failure."""
    from app_state import get_state
    from log_tools import redact

    with _config_write_lock:
        if _mic_device_only(config_data):
            value = config_data['mic_control']['mic_device_id']
            if not _valid_mic_device_id(value):
                return False, 'msg.invalidMicDevice', '无效的麦克风设备 ID'
            token = value or None
            if (config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX) != (token, None):
                config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX = token, None
                config.bump_config_applied_at_ms()
                _notify_mic_device_change(get_state())
            return True, 'msg.configUpdated', '配置已更新'

        snapshot = _snapshot_runtime_config()
        old_self, old_others = config.selected_asr_models()
        old_selections = (config.resolve_asr_model(old_self), config.resolve_asr_model(old_others or old_self))
        try:
            self_model, others_model = _asr_settings_from_payload(config_data)
        except (AttributeError, TypeError, ValueError):
            return False, 'msg.invalidAsrModel', '无效的语音识别模型'
        with _self_config_update():
            result = _update_config(config_data, self_model)
        if not result[0]:
            return result
        endpoint_changed = config.USE_INTERNATIONAL_ENDPOINT != snapshot['USE_INTERNATIONAL_ENDPOINT']
        state = get_state()
        try:
            selections = (config.resolve_asr_model(self_model), config.resolve_asr_model(others_model or self_model))
            if selections != old_selections or endpoint_changed:
                lifecycle = _get_service_lifecycle()
                if lifecycle in {'starting', 'stopping'}:
                    raise RuntimeError('服务正在启动或停止，请稍后重试')
                if lifecycle == 'running' and state is not None:
                    import main as main_module

                    main_module.submit_asr_switch(
                        self_model, others_model, endpoint_changed=endpoint_changed,
                    )
            config.PREFERRED_ASR_BACKEND = self_model
            config.OTHERS_ASR_BACKEND = others_model
        except Exception as exc:
            secrets = [
                secret
                for attr in (*RUNTIME_CREDENTIAL_FIELDS.values(), 'CUSTOM_API_KEY')
                for secret in (getattr(config, attr, ''), snapshot.get(attr, ''))
            ]
            with _self_config_update():
                _restore_runtime_config(snapshot)
            return False, 'msg.asrSwitchFailed', redact(str(exc), secrets)[:500]
        with _self_config_update():
            reverse_enabled = (config_data.get('translation') or {}).get('enable_reverse_translation')
            if reverse_enabled is not None and (
                reverse_enabled or _saved_reverse_translation is not None
            ):
                try:
                    _save_reverse_translation_preference(reverse_enabled)
                except OSError:
                    return False, 'reverse.error', '回译设置保存失败'
            if reverse_enabled is not None:
                config.ENABLE_REVERSE_TRANSLATION = reverse_enabled
            callback = state.recognition_callback if state is not None else None
            confirm = (config_data.get('translation') or {}).get('self_confirm_before_send', config.SELF_CONFIRM_BEFORE_SEND)
            _set_self_confirm_mode(confirm, callback)
            config.bump_config_applied_at_ms()
        if any(getattr(config, field) != snapshot[field] for field in ('MIC_DEVICE_ID', 'MIC_DEVICE_INDEX')):
            _notify_mic_device_change(state)
        spatial_runtime.invalidate()
        if _get_service_lifecycle() == 'running' and getattr(state, 'main_loop', None):
            import main as main_module
            changes = {
                mode: getattr(config, field)
                for mode, field in config.TRANSLATION_TOGGLE_FIELDS.items()
                if getattr(config, field) != snapshot[field]
            }
            mic_changed = any(getattr(config, field) != snapshot[field] for field in (
                'SYNC_VRC_MIC_STATE', 'VRCHAT_MIC_DETECTION_ENABLED', 'VRCHAT_MIC_USER_OPEN',
            ))
            state.main_loop.call_soon_threadsafe(
                _schedule_runtime_config, state, main_module, changes, mic_changed,
            )
        return result


def _schedule_runtime_config(state, main_module, changes, mic_changed):
    async def apply():
        await main_module.set_mode_toggles(state, changes, keep_service_warm=False, retry_modes=True)
        if mic_changed:
            try:
                await main_module.apply_vrc_mic_sync(state)
            except Exception:
                app.logger.warning('Could not apply VRChat microphone sync')
    state.schedule_runtime_task(apply)


def _mic_sync_setting(data, mic):
    for section, field in (
        (data, 'sync_vrc_mic_state'), (data, 'SYNC_VRC_MIC_STATE'),
        (mic, 'sync_vrc_mic_state'), (mic, 'enable_mic_control'),
        (data, 'enable_mic_control'), (data, 'ENABLE_MIC_CONTROL'),
        (data.get('vrchat_mic') or {}, 'sync_vrc_mic_state'),
    ):
        if field in section:
            enabled = section[field]
            if type(enabled) is not bool:
                raise ValueError('sync_vrc_mic_state must be a boolean')
            return enabled
    return config.SYNC_VRC_MIC_STATE


def _update_config(config_data, self_model):
    snapshot = _snapshot_runtime_config()
    try:
        translation = config_data.get('translation', {})
        confirm = translation.get('self_confirm_before_send', config.SELF_CONFIRM_BEFORE_SEND)
        if type(confirm) is not bool:
            return False, 'msg.invalidSelfConfirmSetting', '发送前确认开关必须为布尔值'
        from app_state import get_state
        state = get_state()
        backend = config.resolve_asr_model(self_model)[0]
        callback = state.recognition_callback if state is not None else None
        if confirm and (
            backend == 'custom_audio' or (callback and state.current_asr_backend == 'custom_audio')
        ):
            return False, 'msg.selfConfirmUnsupported', '音频直译不支持发送前确认'
        if 'self_correction_mode' in translation and translation['self_correction_mode'] not in SELF_CORRECTION_MODES:
            return False, 'msg.invalidSelfCorrectionMode', '无效的口述修正模式'
        if ('self_asr_glossary_fix_enabled' in translation
                and type(translation['self_asr_glossary_fix_enabled']) is not bool):
            return False, 'msg.invalidGlossaryFixSetting', '热词音近纠偏开关必须为布尔值'
        if 'enable_reverse_translation' in translation and type(translation['enable_reverse_translation']) is not bool:
            return False, 'msg.invalidToggleSetting', '回译开关必须为布尔值'
        mic = config_data.get('mic_control', {})
        if not isinstance(mic, dict):
            return False, 'msg.invalidMicGainSetting', 'mic_control must be an object'
        if 'mic_device_id' in mic and not _valid_mic_device_id(mic['mic_device_id']):
            return False, 'msg.invalidMicDevice', '无效的麦克风设备 ID'
        try:
            sync_mic = _mic_sync_setting(config_data, mic)
            toggles = _read_toggles(config_data.get('toggles', {}))
            desktop_enabled = config_data.get('desktop_overlay_enabled', _desktop_overlay_enabled())
            if type(desktop_enabled) is not bool:
                raise ValueError('desktop_overlay_enabled must be a boolean')
            vr_enabled = config_data.get('vr_overlay_enabled', _vr_overlay_enabled())
            if type(vr_enabled) is not bool:
                raise ValueError('vr_overlay_enabled must be a boolean')
        except ValueError as exc:
            return False, 'msg.invalidToggleSetting', str(exc)
        mic_auto_gain = mic.get('mic_auto_gain', config.MIC_AUTO_GAIN)
        if not isinstance(mic_auto_gain, bool):
            return False, 'msg.invalidMicGainSetting', 'mic_auto_gain must be a boolean'
        raw_gain = mic.get('mic_gain_db', config.MIC_GAIN_DB)
        try:
            mic_gain_db = float(raw_gain)
        except (TypeError, ValueError, OverflowError):
            return False, 'msg.invalidMicGainSetting', 'mic_gain_db must be a finite number'
        if isinstance(raw_gain, bool) or not math.isfinite(mic_gain_db):
            return False, 'msg.invalidMicGainSetting', 'mic_gain_db must be a finite number'
        api_keys = config_data.get('api_keys') or {}
        mode = (config_data.get('api') or {}).get('mode', config_data.get('API_MODE'))
        if mode in ('bailian', 'custom'):
            if config.API_MODE != mode and 'screen_ocr' not in api_keys:
                config.SCREEN_OCR_API_KEY = ''
            config.API_MODE = mode
        update_runtime_credentials(api_keys, notify=False)

        # 更新ASR配置
        if 'asr' in config_data:
            asr = config_data['asr']
            if 'qwen_audio3_model' in asr:
                model_name = (asr['qwen_audio3_model'] or '').strip()
                config.QWEN_AUDIO3_ASR_MODEL = (
                    model_name or 'qwen-audio-3.1-asr-flash-streaming'
                )
            if 'enable_vad' in asr:
                config.ENABLE_VAD = asr['enable_vad']
            if 'vad_threshold' in asr:
                config.VAD_THRESHOLD = float(asr['vad_threshold'])
            if 'vad_silence_duration_ms' in asr:
                config.VAD_SILENCE_DURATION_MS = int(asr['vad_silence_duration_ms'])
            if 'keepalive_interval' in asr:
                config.KEEPALIVE_INTERVAL = int(asr['keepalive_interval'])
            if 'enable_hot_words' in asr:
                config.ENABLE_HOT_WORDS = asr['enable_hot_words']
            if 'use_international_endpoint' in asr:
                config.USE_INTERNATIONAL_ENDPOINT = bool(asr['use_international_endpoint'])

        # 自定义 API（OpenAI 兼容）
        if 'custom_api' in config_data and config_data['custom_api']:
            ca = config_data['custom_api']
            if 'base_url' in ca:
                config.CUSTOM_API_BASE_URL = (ca['base_url'] or '').strip()
            if 'key' in ca:
                config.CUSTOM_API_KEY = (ca['key'] or '').strip()
            if 'model' in ca:
                config.CUSTOM_API_MODEL = (ca['model'] or '').strip()
            if 'target_language' in ca:
                config.CUSTOM_API_TARGET_LANGUAGE = (ca['target_language'] or 'ja').strip()
            if 'timeout' in ca:
                try:
                    config.CUSTOM_API_TIMEOUT = int(ca['timeout'])
                except (TypeError, ValueError):
                    config.CUSTOM_API_TIMEOUT = 30
            if 'prompt' in ca:
                config.CUSTOM_API_PROMPT = ca['prompt'] or ''
            if 'audio_format' in ca:
                af = (ca['audio_format'] or 'wav').strip().lower()
                config.CUSTOM_API_AUDIO_FORMAT = af if af in ('wav', 'mp3', 'flac') else 'wav'

        # VRChat 麦克风检测设置
        if 'vrchat_mic' in config_data and config_data['vrchat_mic']:
            vm = config_data['vrchat_mic']
            if 'detection_enabled' in vm:
                config.VRCHAT_MIC_DETECTION_ENABLED = bool(vm['detection_enabled'])
            if 'user_open' in vm:
                v = vm['user_open']
                config.VRCHAT_MIC_USER_OPEN = True if v is True else (False if v is False else None)

        if 'vad' in config_data and config_data['vad']:
            vad = config_data['vad']
            if 'enabled' in vad:
                config.VAD_ENABLED = bool(vad['enabled'])
            if 'mode' in vad:
                mode = str(vad['mode'] or 'silero')
                config.LOCAL_VAD_MODE = mode if mode in ('silero', 'energy') else 'silero'
            if 'threshold' in vad:
                config.LOCAL_VAD_THRESHOLD = float(vad['threshold'])
            if 'min_speech_duration' in vad:
                config.LOCAL_VAD_MIN_SPEECH_DURATION = float(vad['min_speech_duration'])
            if 'max_speech_duration' in vad:
                config.LOCAL_VAD_MAX_SPEECH_DURATION = float(vad['max_speech_duration'])
            if 'silence_duration' in vad:
                config.LOCAL_VAD_SILENCE_DURATION = float(vad['silence_duration'])
            if 'pre_speech_duration' in vad:
                config.LOCAL_VAD_PRE_SPEECH_DURATION = max(0.0, float(vad['pre_speech_duration']))

        # 更新翻译配置
        if 'translation' in config_data:
            trans = config_data['translation']
            if 'self_correction_mode' in trans:
                config.SELF_CORRECTION_MODE = trans['self_correction_mode']
            if 'self_asr_glossary_fix_enabled' in trans:
                config.SELF_ASR_GLOSSARY_FIX_ENABLED = trans['self_asr_glossary_fix_enabled']
            if 'enable_translation' in trans:
                config.ENABLE_TRANSLATION = trans['enable_translation']
            if 'source_language' in trans:
                config.SOURCE_LANGUAGE = trans['source_language']
            if 'target_language' in trans:
                config.TARGET_LANGUAGE = trans['target_language']
            if 'secondary_target_language' in trans:
                config.SECONDARY_TARGET_LANGUAGE = trans['secondary_target_language'] if trans['secondary_target_language'] else None
            if 'fallback_language' in trans:
                config.FALLBACK_LANGUAGE = trans['fallback_language'] if trans['fallback_language'] else None
            if 'api_type' in trans:
                api_type = trans['api_type']
                api_type = getattr(config, 'DEPRECATED_TRANSLATION_API_TYPES', {}).get(api_type, api_type)
                config.TRANSLATION_API_TYPE = api_type
                # 前端的"流式翻译模式"开关会将 api_type 设为 'openrouter_streaming'
                # 此时启用部分结果翻译（实时翻译未完成的句子）
                config.TRANSLATE_PARTIAL_RESULTS = api_type == 'openrouter_streaming'
            if 'llm_base_url' in trans:
                config.LLM_BASE_URL = (trans['llm_base_url'] or '').strip()
            if 'llm_model' in trans:
                config.LLM_MODEL = (trans['llm_model'] or '').strip()
            if 'llm_translation_formality' in trans:
                config.LLM_TRANSLATION_FORMALITY = _sanitize_llm_translation_formality(
                    trans['llm_translation_formality']
                )
            if 'llm_translation_style' in trans:
                config.LLM_TRANSLATION_STYLE = _sanitize_llm_translation_style(
                    trans['llm_translation_style']
                )
            if 'openai_compat_extra_body_json' in trans:
                raw_extra_body = (trans['openai_compat_extra_body_json'] or '').strip()
                if raw_extra_body:
                    parsed_extra_body = json.loads(raw_extra_body)
                    if not isinstance(parsed_extra_body, dict):
                        raise ValueError('OpenAI 兼容 extra_body 必须是 JSON 对象')
                config.OPENAI_COMPAT_EXTRA_BODY_JSON = raw_extra_body
            if 'llm_parallel_fastest_mode' in trans:
                mode = trans['llm_parallel_fastest_mode']
                if mode not in ('off', 'final_only', 'all'):
                    _restore_runtime_config(snapshot)
                    return (
                        False,
                        'msg.invalidParallelFastestMode',
                        '并行双发模式必须是 off、final_only 或 all',
                    )
                config.LLM_PARALLEL_FASTEST_MODE = mode
            elif 'enable_llm_parallel_fastest' in trans:
                config.LLM_PARALLEL_FASTEST_MODE = (
                    'final_only' if trans['enable_llm_parallel_fastest'] else 'off'
                )
            if 'show_partial_results' in trans:
                config.SHOW_PARTIAL_RESULTS = trans['show_partial_results']
            if 'enable_furigana' in trans:
                config.ENABLE_JA_FURIGANA = trans['enable_furigana']
            if 'enable_pinyin' in trans:
                config.ENABLE_ZH_PINYIN = trans['enable_pinyin']
            if 'enable_arabic_reshaper' in trans:
                config.ENABLE_ARABIC_RESHAPER = bool(trans['enable_arabic_reshaper'])
            if 'remove_trailing_period' in trans:
                config.REMOVE_TRAILING_PERIOD = bool(trans['remove_trailing_period'])
            if 'text_fancy_style' in trans:
                config.TEXT_FANCY_STYLE = sanitize_text_fancy_style(trans['text_fancy_style'])
            if 'show_original_and_lang_tag' in trans:
                config.SHOW_ORIGINAL_AND_LANG_TAG = bool(trans['show_original_and_lang_tag'])
        
        local_translation = config_data.get('local_translation') or {}
        if not isinstance(local_translation, dict):
            raise ValueError('Invalid local translation settings')
        if 'model' in local_translation:
            model = local_translation['model']
            if not isinstance(model, str) or model not in local_translation_models.LOCAL_TRANSLATION_MODELS:
                raise ValueError('Unknown local translation model')
            config.LOCAL_TRANSLATION_MODEL = model
        if 'custom_path' in local_translation:
            path = local_translation['custom_path']
            if not isinstance(path, str):
                raise ValueError('Invalid local translation model path')
            config.LOCAL_TRANSLATION_CUSTOM_PATH = path.strip()
        for field, minimum in (('n_gpu_layers', -1), ('n_ctx', 128)):
            if field in local_translation:
                value = local_translation[field]
                if type(value) is not int or value < minimum:
                    raise ValueError(f'Invalid local translation {field}')
                setattr(config, f'LOCAL_TRANSLATION_{field.upper()}', value)

        # 更新麦克风控制配置
        if 'mic_control' in config_data:
            if 'mic_auto_gain' in mic:
                config.MIC_AUTO_GAIN = mic_auto_gain
            if 'mic_gain_db' in mic:
                config.MIC_GAIN_DB = config.clamp_mic_gain_db(mic_gain_db)
            if 'mute_delay_seconds' in mic:
                config.MUTE_DELAY_SECONDS = float(mic['mute_delay_seconds'])
            if 'enable_double_mute_clear' in mic:
                config.ENABLE_DOUBLE_MUTE_CLEAR = bool(mic['enable_double_mute_clear'])
            if 'mic_device_id' in mic:
                config.MIC_DEVICE_ID = mic['mic_device_id'] or None
                config.MIC_DEVICE_INDEX = None
            elif 'mic_device_index' in mic:
                # 旧页面传来的设备序号：录音按设备 ID 选麦克风，序号对不上，
                # 留着会让自我模式一直打不开麦克风，所以改用系统默认
                if mic['mic_device_index'] not in (None, ''):
                    print('[Audio] 网页传来的是旧版麦克风序号，已改用系统默认麦克风，请在网页上重新选择麦克风')
                config.MIC_DEVICE_ID = None
                config.MIC_DEVICE_INDEX = None

        # 更新语言检测器配置
        if 'language_detector' in config_data:
            ld = config_data['language_detector']
            if 'type' in ld:
                config.LANGUAGE_DETECTOR_TYPE = ld['type']

        # 更新智能目标语言配置
        if 'smart_target_language' in config_data:
            st = config_data['smart_target_language']
            if 'primary_enabled' in st:
                config.SMART_TARGET_PRIMARY_ENABLED = bool(st['primary_enabled'])
                # 同步更新废弃变量以维持旧逻辑兼容
                config.SMART_TARGET_LANGUAGE_ENABLED = config.SMART_TARGET_PRIMARY_ENABLED
            if 'secondary_enabled' in st:
                config.SMART_TARGET_SECONDARY_ENABLED = bool(st['secondary_enabled'])
                # 同步更新废弃变量以维持旧逻辑兼容
                config.SMART_TARGET_LANGUAGE_COUNT = 2 if config.SMART_TARGET_SECONDARY_ENABLED else 1
                config.SMART_TARGET_LANGUAGE_ENABLED = config.SMART_TARGET_PRIMARY_ENABLED or config.SMART_TARGET_SECONDARY_ENABLED
            if 'strategy' in st:
                config.SMART_TARGET_LANGUAGE_STRATEGY = str(st['strategy'])
            if 'window_size' in st:
                config.SMART_TARGET_LANGUAGE_WINDOW_SIZE = int(st['window_size'])
            if 'exclude_self_language' in st:
                config.SMART_TARGET_LANGUAGE_EXCLUDE_SELF_LANGUAGE = bool(st['exclude_self_language'])
            if 'min_samples' in st:
                config.SMART_TARGET_LANGUAGE_MIN_SAMPLES = int(st['min_samples'])

            from streaming_translation import config_from_module
            from app_state import get_smart_selector
            get_smart_selector().reload_config(config_from_module(config))

        if 'others_translation' in config_data and config_data['others_translation']:
            ot = config_data['others_translation']
            if 'enabled' in ot:
                config.OTHERS_TRANSLATION_ENABLED = bool(ot['enabled'])
            if 'speaker_similarity' in ot:
                try:
                    config.OTHERS_SPEAKER_SIMILARITY = float(ot['speaker_similarity'])
                except (TypeError, ValueError):
                    pass
            if 'history_limit' in ot:
                try:
                    config.OTHERS_HISTORY_LIMIT = max(1, int(ot['history_limit']))
                except (TypeError, ValueError):
                    pass
            if 'target_language' in ot:
                lang = canonicalize_output_language(ot.get('target_language')) or ''
                config.OTHERS_TARGET_LANGUAGE = lang

        _apply_spatial_config(config_data)

        if isinstance(config_data.get('display'), dict) and 'mode' in config_data['display']:
            config.DISPLAY_MODE = _normalize_display_mode(config_data['display'].get('mode'))
        config.DESKTOP_OVERLAY_ENABLED = desktop_enabled
        config.VR_OVERLAY_ENABLED = vr_enabled

        if 'panel' in config_data:
            panel = config_data['panel']
            if 'width' in panel:
                config.PANEL_WIDTH = max(300, int(panel['width']))
            if 'desktop_snip_hotkey' in panel:
                hotkey = str(panel.get('desktop_snip_hotkey') or '').strip() or 'Alt+Shift+Q'
                config.DESKTOP_SNIP_HOTKEY = hotkey
                _notify_desktop_hotkey_changed(hotkey)

        if 'osc' in config_data:
            osc = config_data['osc']
            if 'compat_mode' in osc:
                config.OSC_COMPAT_MODE = bool(osc['compat_mode'])
            if 'compat_listen_port' in osc:
                try:
                    p = int(osc['compat_listen_port'])
                except (TypeError, ValueError):
                    p = 9001
                config.OSC_COMPAT_LISTEN_PORT = max(1, min(65535, p))
            if 'bypass_udp_port_check' in osc:
                config.BYPASS_OSC_UDP_PORT_CHECK = bool(osc['bypass_udp_port_check'])
            if 'send_error_messages' in osc:
                config.OSC_SEND_ERROR_MESSAGES = bool(osc['send_error_messages'])
            if 'send_target_port' in osc:
                try:
                    p = int(osc['send_target_port'])
                except (TypeError, ValueError):
                    p = 9000
                config.OSC_SEND_TARGET_PORT = max(1, min(65535, p))

        if is_local_asr_ui_enabled() and 'local_asr' in config_data and config_data['local_asr']:
            local_asr = config_data['local_asr']
            if 'engine' in local_asr:
                _eng = str(local_asr['engine'] or 'sensevoice')
                if _eng not in LOCAL_ASR_ENGINES:
                    _eng = 'sensevoice'
                config.LOCAL_ASR_ENGINE = _eng
            if 'vad_mode' in local_asr and 'vad' not in config_data:
                mode = str(local_asr['vad_mode'] or 'silero')
                config.LOCAL_VAD_MODE = mode if mode in ('silero', 'energy') else 'silero'
            if 'vad_threshold' in local_asr and 'vad' not in config_data:
                config.LOCAL_VAD_THRESHOLD = float(local_asr['vad_threshold'])
            if 'min_speech_duration' in local_asr and 'vad' not in config_data:
                config.LOCAL_VAD_MIN_SPEECH_DURATION = float(local_asr['min_speech_duration'])
            if 'max_speech_duration' in local_asr and 'vad' not in config_data:
                config.LOCAL_VAD_MAX_SPEECH_DURATION = float(local_asr['max_speech_duration'])
            if 'silence_duration' in local_asr and 'vad' not in config_data:
                config.LOCAL_VAD_SILENCE_DURATION = float(local_asr['silence_duration'])
            if 'pre_speech_duration' in local_asr and 'vad' not in config_data:
                config.LOCAL_VAD_PRE_SPEECH_DURATION = max(0.0, float(local_asr['pre_speech_duration']))
            if 'incremental_asr' in local_asr:
                config.LOCAL_INCREMENTAL_ASR = bool(local_asr['incremental_asr'])
            if 'interim_interval' in local_asr:
                config.LOCAL_INTERIM_INTERVAL = float(local_asr['interim_interval'])
        
        config.set_vrc_mic_sync(sync_mic)
        _store_toggles(toggles)
        return True, 'msg.configUpdated', '配置已更新'
    except json.JSONDecodeError:
        _restore_runtime_config(snapshot)
        return False, 'msg.invalidExtraBodyJson', 'OpenAI 兼容 extra_body 不是合法的 JSON 对象'
    except ValueError as e:
        _restore_runtime_config(snapshot)
        if 'extra_body' in str(e):
            return False, 'msg.invalidExtraBodyJson', str(e)
        app.logger.warning('Configuration update failed')
        return False, 'msg.configUpdateFailed', '配置更新失败'
    except Exception:
        _restore_runtime_config(snapshot)
        app.logger.warning('Configuration update failed')
        return False, 'msg.configUpdateFailed', '配置更新失败'


async def _drain_service_loop():
    current = asyncio.current_task()
    pending = [task for task in asyncio.all_tasks() if task is not current]
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


def run_service_async(initial_modes=None, *, keep_service_warm=False):
    """Own the service loop, including its default executor, until cleanup ends."""
    global service_loop, stop_event, _startup_toggles_pending, _startup_keys_changed
    loop = asyncio.new_event_loop()
    service_loop = loop
    asyncio.set_event_loop(loop)

    def _lifecycle_callback(lifecycle: str, recognition_active: Optional[bool] = None):
        global stop_event, _startup_toggles_pending, _startup_keys_changed
        from app_state import get_state
        state = get_state()
        with service_status_lock:
            if lifecycle in {'starting', 'running'} and _get_service_lifecycle() == 'stopping':
                if state is not None and state.stop_event is not None:
                    state.stop_event.set()
                return
            if lifecycle == 'stopped':
                return  # Publish stopped after the default executor has joined.
            if lifecycle == 'starting':
                stop_event = getattr(state, 'stop_event', None)
            _set_service_status(lifecycle=lifecycle, recognition_active=recognition_active)
            if lifecycle == 'running' and _startup_toggles_pending:
                state.schedule_runtime_task(_apply_startup_toggles, state, _startup_keys_changed)
                _startup_toggles_pending = _startup_keys_changed = False

    try:
        import main
        loop.run_until_complete(main.main(
            keep_oscquery_alive=True,
            lifecycle_callback=_lifecycle_callback,
            initial_modes=initial_modes,
            keep_alive_when_all_stopped=keep_service_warm,
        ))
    except Exception as exc:
        print(f'Service error: {exc}')
    finally:
        _set_service_status(lifecycle='stopping', recognition_active=False)
        try:
            loop.run_until_complete(_drain_service_loop())
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
        finally:
            loop.close()
            asyncio.set_event_loop(None)
            with service_status_lock:
                service_loop = None
                stop_event = None
                _startup_toggles_pending = _startup_keys_changed = False
                _set_service_status(lifecycle='stopped', recognition_active=False)


def _vrcx_context_endpoint_from_request() -> str:
    host = request.host or '127.0.0.1:5001'
    port = request.environ.get('SERVER_PORT') or '5001'
    if ':' in host:
        maybe_port = host.rsplit(':', 1)[-1]
        if maybe_port.isdigit():
            port = maybe_port
    return f'http://127.0.0.1:{port}/vrcx/context'


@app.route('/')
def index():
    """主页面"""
    import personalization
    import ui_locale
    # 个性化（配色、首页图片和文字）在服务端就塞进页面，打开时不会先闪一下默认的绿色
    try:
        custom = personalization.load()
    except Exception as exc:
        print(f'[个性化] 读取失败，用默认样子：{exc}')
        custom = personalization.sanitize({})
    # 安装版窗口里 navigator.languages 不一定是 Windows 的显示语言，直接告诉页面
    return render_template('index.html', system_ui_language=ui_locale.system_ui_language(),
                           app_version=APP_VERSION, personalization=custom,
                           repo_url=GITHUB_REPO_URL, releases_url=GITHUB_RELEASES_URL)


_show_window_handler = None


def set_show_window_handler(handler) -> None:
    """安装版（run_ui）注册：再次打开程序时把已在运行的主窗口叫出来。"""
    global _show_window_handler
    _show_window_handler = handler


@app.route('/api/show-window', methods=['POST'])
def show_window_route():
    """只能同时运行一个：第二个实例调这个接口，让这边显示主窗口后自己退出。"""
    handler = _show_window_handler
    if handler is None:
        return jsonify({'success': False, 'message': 'no window'})
    try:
        return jsonify({'success': bool(handler())})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


_quit_handler = None


def set_quit_handler(handler) -> None:
    """安装版（run_ui）注册：和托盘「退出」一样正常退出。"""
    global _quit_handler
    _quit_handler = handler


@app.route('/api/quit', methods=['POST'])
def quit_route():
    """安装程序覆盖升级前调：让程序自己退出，网页存储（Key、设置）写完再走，不用强制结束。开发版没有登记，什么都不做。"""
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    handler = _quit_handler
    if handler is None:
        return jsonify({'success': False, 'message': 'not supported'})
    try:
        handler()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/ui-language', methods=['GET', 'POST'])
def ui_language_route():
    """网页确定界面语言后报上来；悬浮窗、托盘、VR 附属程序都跟着它。"""
    import ui_locale
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        ui_locale.set_ui_language(data.get('language'))
    return jsonify({'success': True, 'language': ui_locale.current_ui_language(),
                    'system': ui_locale.system_ui_language()})


@app.route('/api/config', methods=['GET'])
def get_config():
    """获取配置"""
    with _config_write_lock:
        return jsonify({**get_config_dict(), 'reverse_translation_persisted': _saved_reverse_translation is not None})


@app.route('/api/features', methods=['GET'])
def get_features():
    """获取按构建/依赖裁剪后的前端功能开关。"""
    return jsonify(_get_feature_flags())


@app.route('/api/vrcx-bridge/script', methods=['GET'])
def get_vrcx_bridge_script():
    """Return the VRCX console bridge script with the current localhost endpoint."""
    endpoint = _vrcx_context_endpoint_from_request()
    return jsonify({
        'success': True,
        'endpoint': endpoint,
        'script': build_console_script(endpoint),
        'status': get_vrcx_bridge_status(),
    })


@app.route('/api/vrcx-bridge/status', methods=['GET'])
def get_vrcx_bridge_status_api():
    """Return the latest VRCX bridge receive status without exposing the token."""
    return jsonify(get_vrcx_bridge_status())


@app.route('/vrcx/context', methods=['POST', 'OPTIONS'])
def receive_vrcx_context():
    """Receive compact VRCX context posted by the console bridge script."""
    if request.method == 'OPTIONS':
        return ('', 204)

    token = request.args.get('token', '')
    ok, reason = store_vrcx_context_payload(token, request.get_data(cache=False))
    if not ok:
        status_code = 403 if reason == 'invalid token' else 400
        return jsonify({'success': False, 'message': reason}), status_code
    return ('', 204)


def _local_translation_config_dict():
    return {
        'model': config.LOCAL_TRANSLATION_MODEL,
        'custom_path': config.LOCAL_TRANSLATION_CUSTOM_PATH,
        'n_gpu_layers': config.LOCAL_TRANSLATION_N_GPU_LAYERS,
        'n_ctx': config.LOCAL_TRANSLATION_N_CTX,
    }


@app.route('/api/local-translation/status', methods=['GET'])
def local_translation_status():
    from local_asr.model_manager import qwen_llama_runtime_dir

    selected = _local_translation_config_dict()
    runtime = qwen_llama_runtime_dir()
    models = {}
    for model_id, entry in local_translation_models.LOCAL_TRANSLATION_MODELS.items():
        cached = local_translation_models.is_model_ready(model_id, selected['custom_path'])
        models[model_id] = {
            'name': entry['name'],
            'downloadable': 'url' in entry,
            'cached': cached,
            'ready': cached and runtime is not None,
        }
    return jsonify(
        models=models, active_model=selected['model'] if config.TRANSLATION_API_TYPE == 'local_llm' else None,
        selected_model=selected['model'], runtime_available=runtime is not None,
        runtime_path=str(runtime) if runtime is not None else None,
        storage_path=str(local_translation_models.storage_dir()),
        download=local_translation_models.get_download_status(),
    )


@app.route('/api/local-translation/download', methods=['POST'])
def local_translation_download():
    payload = request.get_json(silent=True)
    model = payload.get('model') if isinstance(payload, dict) else None
    if not isinstance(model, str):
        return jsonify(success=False), 400
    try:
        started = local_translation_models.download_local_translation_model(model)
    except ValueError:
        return jsonify(success=False), 400
    return jsonify(success=True, started=started, download=local_translation_models.get_download_status())


@app.route('/api/local-asr/status', methods=['GET'])
def get_local_asr_status():
    """获取本地 ASR 下载/可用状态。"""
    if not is_local_asr_build_enabled():
        return jsonify({'success': False, 'message': 'Local ASR is disabled in this build'}), 404

    engines = {}
    for engine in LOCAL_ASR_ENGINES:
        try:
            engines[engine] = get_engine_status(engine)
        except Exception as e:
            engines[engine] = {
                'engine': engine,
                'display_name': LOCAL_ASR_DISPLAY_NAMES.get(engine, engine),
                'ready': False,
                'error': str(e),
            }
    return jsonify({
        'success': True,
        'ui_enabled': is_local_asr_ui_enabled(),
        'engines': engines,
        'download': get_download_status(),
    })


def _asr_models_payload():
    self_model, others_model = config.selected_asr_models()
    international = config.USE_INTERNATIONAL_ENDPOINT
    effective_self = self_model or config.auto_asr_model()
    effective_others = others_model or effective_self
    return {
        'success': True,
        'self_model': self_model,
        'others_model': others_model,
        'effective_self': 'qwen_audio3' if effective_self == 'dashscope' and international else effective_self,
        'effective_others': 'qwen_audio3' if effective_others == 'dashscope' and international else effective_others,
        'models': [
            {'id': model, 'available': not (
                (model == 'dashscope' and international)
                or (model.startswith('local:') and not is_local_asr_build_enabled())
            ), 'reason': 'asr.dashscopeDisabled' if model == 'dashscope' and international else None}
            for model in config.ASR_MODEL_IDS
        ],
    }


@app.route('/api/asr/models', methods=['GET', 'POST'])
def asr_models_api():
    if request.method == 'GET':
        return jsonify(_asr_models_payload())
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not set(data).intersection({'self_model', 'others_model'}):
        return jsonify(success=False, message_id='msg.invalidAsrModel', message='请选择语音识别模型'), 400
    update = {}
    if 'self_model' in data:
        update['asr'] = {'model': data['self_model']}
    if 'others_model' in data:
        update['others_translation'] = {'asr_model': data['others_model']}
    ok, message_id, message = update_config(update)
    if not ok:
        return jsonify(success=False, message_id=message_id, message=message), (
            400 if message_id == 'msg.invalidAsrModel' else 409
        )
    return jsonify(_asr_models_payload())


@app.route('/api/local-asr/download', methods=['POST'])
def download_local_asr():
    """后台下载本地 ASR 模型与运行时。"""
    if not is_local_asr_build_enabled():
        return jsonify({'success': False, 'message': 'Local ASR is disabled in this build'}), 404

    data = request.json or {}
    engine = str(data.get('engine') or getattr(config, 'LOCAL_ASR_ENGINE', 'sensevoice'))
    if engine not in LOCAL_ASR_ENGINES:
        return jsonify({'success': False, 'message': f'Unsupported engine: {engine}'}), 400

    if not start_model_download(engine):
        return jsonify({'success': False, 'message': 'Another local ASR download is already running'}), 409

    return jsonify({'success': True, 'message': 'download started', 'engine': engine})


@app.route('/api/local-asr/download-progress', methods=['GET'])
def get_local_asr_download_progress():
    """查询本地 ASR 下载状态。"""
    if not is_local_asr_build_enabled():
        return jsonify({'success': False, 'message': 'Local ASR is disabled in this build'}), 404
    return jsonify({'success': True, **get_download_status()})


@app.route('/api/credentials/status', methods=['GET'])
@app.route('/api/env', methods=['GET'])
def get_credential_status():
    """获取进程内凭据状态；旧 /api/env 路径仅用于向后兼容。"""
    llm_api_key_set = bool(
        str(getattr(config, 'LLM_API_KEY', '') or '').strip()
        or str(getattr(config, 'OPENAI_API_KEY', '') or '').strip()
    )
    return jsonify({
        'llm': {
            'api_key_set': llm_api_key_set,
        },
    })


@app.route('/api/config', methods=['POST'])
def update_config_api():
    """更新配置"""
    try:
        config_data = request.json
        translation = config_data.get('translation') if isinstance(config_data, dict) else None
        if (isinstance(translation, dict) and 'enable_reverse_translation' in translation
                and not _is_local_same_origin_request()):
            return jsonify(success=False, message='forbidden'), 403
        success, message_id, message = update_config(config_data)
        if success:
            # 如果服务正在运行，通知主服务线程热应用运行时配置（无需重启识别线程）
            try:
                if not _mic_device_only(config_data) and _get_service_lifecycle() == 'running' and service_loop is not None:
                    import main as main_module
                    # 在主服务的事件循环线程安全地调度热更新操作
                    service_loop.call_soon_threadsafe(main_module.reinitialize_translator_compat)
            except Exception as e:
                print(f'Error notifying service to reload translator: {e}')

            return jsonify({
                'success': True,
                'message_id': message_id,
                'message': message,
                **_toggle_status(config_only=True),
                'config_applied_at_ms': int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0),
            })
        else:
            status_code = 400 if message_id in {
                'msg.invalidExtraBodyJson', 'msg.invalidSelfCorrectionMode', 'msg.invalidGlossaryFixSetting',
                'msg.invalidSelfConfirmSetting', 'msg.selfConfirmUnsupported', 'msg.invalidAsrModel',
                'msg.invalidMicGainSetting',
                'msg.invalidMicDevice',
                'msg.invalidToggleSetting',
            } else 500
            if message_id == 'msg.asrSwitchFailed':
                status_code = 409
            return jsonify({'success': False, 'message_id': message_id, 'message': message}), status_code
    except Exception as e:
        print(f'Error updating config: {e}')
        return jsonify({'success': False, 'message_id': 'msg.configUpdateFailed', 'message': '配置更新失败'}), 500


@app.route('/api/ipc_status', methods=['GET'])
def get_ipc_status():
    """获取 IPC 连接状态"""
    from osc_manager import osc_manager
    ipc_client = getattr(osc_manager, '_ipc_client', None)
    
    if ipc_client is None:
        return jsonify({"connected": False, "mode": "standalone"})
        
    return jsonify({
        "connected": ipc_client.is_connected(),
        "mode": ipc_client.get_mode()
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    """获取服务状态"""
    status = _snapshot_service_status()
    status['target_language'] = config.TARGET_LANGUAGE
    # 悬浮窗快捷按钮、语音控制插件也会改这几个，网页轮询时跟着改表单（不然下次保存又改回去）
    status['secondary_target_language'] = getattr(config, 'SECONDARY_TARGET_LANGUAGE', None) or ''
    status['others_target_language'] = getattr(config, 'OTHERS_TARGET_LANGUAGE', '') or ''
    status['spatial'] = _spatial_payload()
    with _config_write_lock:
        status['config_applied_at_ms'] = int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0)
        status['reverse_translation_enabled'] = _reverse_translation_enabled()
    from app_state import get_state
    state = get_state()
    status.update(_toggle_status(state))
    if status['running'] and state is not None:
        status['recognition_active'] = getattr(state, 'recognition_active', False)
    selection = getattr(state, 'self_asr_selection', None)
    if selection is not None:
        backend, engine = selection
        status['backend'] = f'local:{engine}' if engine else backend
    status['self_confirm_mode'] = config.SELF_CONFIRM_BEFORE_SEND
    status['self_confirm_supported'] = self_confirm.supported(state)
    status['backend_boot_ms'] = int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0)
    status['local_asr_ui_enabled'] = is_local_asr_ui_enabled()
    status['modes'] = _snapshot_mode_status()
    status['others_status'] = _others_status(state, status['modes'])
    status['display_mode'] = _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop'))
    status['desktop_overlay_enabled'] = _desktop_overlay_enabled()
    try:
        from panel_launcher import has_running_panel
        status['desktop_overlay_running'] = bool(has_running_panel())
    except Exception:
        status['desktop_overlay_running'] = False
    status['vr_overlay_enabled'] = _vr_overlay_enabled()
    try:
        import vr_bridge
        status['vr_overlay'] = vr_bridge.overlay_status()
    except Exception:
        status['vr_overlay'] = {'connected': False, 'ready': False, 'applied_reset_version': 0}
    return jsonify(status)


SERVICE_MODES = ('self', 'others')


def _toggle_status(state=None, *, config_only=False):
    if not config_only and state is None:
        from app_state import get_state
        state = get_state()
    live = state is not None and not config_only and _get_service_lifecycle() == 'running'
    return {
        'toggles': {
            mode: bool(getattr(state, f'{mode}_enabled', getattr(config, field))) if live else bool(getattr(config, field))
            for mode, field in config.TRANSLATION_TOGGLE_FIELDS.items()
        },
        'sync_vrc_mic_state': bool(config.SYNC_VRC_MIC_STATE),
    }


def _read_toggles(body):
    if not isinstance(body, dict):
        raise ValueError('toggles must be an object')
    changes = {mode: body[mode] for mode in config.TRANSLATION_TOGGLE_FIELDS if mode in body}
    if any(type(value) is not bool for value in changes.values()):
        raise ValueError('translation toggles must be booleans')
    return changes


def _store_toggles(changes):
    for mode, enabled in changes.items():
        setattr(config, config.TRANSLATION_TOGGLE_FIELDS[mode], enabled)


def _snapshot_mode_status() -> dict:
    """三个模式各自的状态：stopped / starting / running / stopping / error: ..."""
    modes = {mode: 'stopped' for mode in SERVICE_MODES}
    lifecycle = _get_service_lifecycle()
    try:
        from app_state import get_state
        app_state = get_state()
        if app_state is not None:
            for mode in SERVICE_MODES:
                value = str(app_state.mode_status.get(mode, 'stopped'))
                # 服务已停：只保留出错信息（让网页能看到为什么没启动成功）
                if lifecycle != 'stopped' or value.startswith('error'):
                    modes[mode] = value
    except Exception:
        pass
    if lifecycle == 'stopped':
        return modes
    with _pending_modes_lock:
        for mode in _pending_modes:
            if modes.get(mode) == 'stopped':
                modes[mode] = 'starting'
    return modes


def _others_status(state, modes):
    registry = getattr(state, 'others_speaker_registry', None)
    return {
        'enabled': modes['others'] == 'running',
        'capture_status': getattr(state, 'others_capture_status', 'idle'),
        'capture_pid': getattr(state, 'others_capture_pid', None),
        'speaker_count': int(registry.count) if registry is not None else 0,
    }


# 服务还在 starting 时收到的启动请求，服务起来后补上
_pending_modes: set = set()
_pending_modes_lock = threading.Lock()


def _sanitize_modes(raw) -> list:
    if isinstance(raw, str):
        raw = [raw]
    modes = []
    for item in raw or []:
        mode = str(item).strip().lower()
        if mode in SERVICE_MODES and mode not in modes:
            modes.append(mode)
    return modes


def _wait_for_lifecycle(targets: set, timeout: float) -> str:
    deadline = time.time() + timeout
    lifecycle = _get_service_lifecycle()
    while lifecycle not in targets and time.time() < deadline:
        time.sleep(0.2)
        lifecycle = _get_service_lifecycle()
    return lifecycle


def _start_service_thread(modes, *, keep_service_warm=False) -> None:
    global service_thread
    with _service_control_lock:
        if _shutting_down or _get_service_lifecycle() != 'stopped':
            raise RuntimeError('服务正在启动或停止，请稍后再试')
        backend = _sanitize_preferred_backend(config.PREFERRED_ASR_BACKEND)
        _set_service_status(lifecycle='starting', recognition_active=False, backend=backend)
        service_thread = threading.Thread(
            target=run_service_async, args=(tuple(modes),),
            kwargs={'keep_service_warm': keep_service_warm}, daemon=True,
        )
        try:
            service_thread.start()
        except BaseException:
            service_thread = None
            _set_service_status(lifecycle='stopped', recognition_active=False)
            raise


@app.route('/api/toggles', methods=['GET', 'POST'])
def toggles_route():
    success, code, message = True, 200, ''
    if request.method == 'POST':
        data = request.get_json(silent=True)
        try:
            changes = _read_toggles(data)
            credentials = data.get('api_keys', {})
            if not isinstance(credentials, dict):
                raise ValueError('api_keys must be an object')
        except ValueError as exc:
            return jsonify({'success': False, **_toggle_status(), 'modes': _snapshot_mode_status(),
                            'lifecycle': _get_service_lifecycle(), 'message': str(exc)}), 400
        with _config_write_lock:
            lifecycle = _get_service_lifecycle()
            warm_requested = not changes or any(mode in changes for mode in SERVICE_MODES)
            if lifecycle == 'stopping':
                success, code, message = False, 409, '服务正在停止，请稍后再试'
            else:
                try:
                    old_keys = tuple(getattr(config, field) for field in RUNTIME_CREDENTIAL_FIELDS.values())
                    update_runtime_credentials(credentials, notify=False)
                    keys_changed = old_keys != tuple(getattr(config, field) for field in RUNTIME_CREDENTIAL_FIELDS.values())
                    if keys_changed:
                        spatial_runtime.invalidate()
                    _store_toggles(changes)
                    if changes:
                        config.bump_config_applied_at_ms()
                    if lifecycle == 'stopped' and warm_requested:
                        modes = [mode for mode in SERVICE_MODES if getattr(config, config.TRANSLATION_TOGGLE_FIELDS[mode])]
                        _start_service_thread(modes, keep_service_warm=True)
                    elif lifecycle == 'running':
                        import main as main_module
                        if keys_changed and service_loop is not None:
                            service_loop.call_soon_threadsafe(main_module.reinitialize_translator_compat)
                        main_module.submit_runtime_action(
                            main_module.set_mode_toggles, changes,
                            keep_service_warm=warm_requested, retry_modes=keys_changed,
                        )
                    elif lifecycle == 'starting':
                        _queue_startup_toggles(keys_changed)
                except Exception:
                    success, code, message = False, 503, '无法更新翻译开关'
        panel_options = data.get('panel_options')
        if success and isinstance(panel_options, dict):
            _auto_launch_startup_overlays(panel_options)
    return jsonify({'success': success, **_toggle_status(), 'modes': _snapshot_mode_status(),
                    'lifecycle': _get_service_lifecycle(), 'message': message,
                    'desktop_overlay_enabled': _desktop_overlay_enabled(),
                    'vr_overlay_enabled': _vr_overlay_enabled(),
                    'config_applied_at_ms': config.CONFIG_APPLIED_AT_MS}), code


def _queue_startup_toggles(keys_changed):
    global _startup_toggles_pending, _startup_keys_changed
    from app_state import get_state
    with service_status_lock:
        lifecycle = _get_service_lifecycle()
        if lifecycle == 'starting':
            _startup_toggles_pending = True
            _startup_keys_changed |= keys_changed
        elif lifecycle == 'running':
            state = get_state()
            if state is not None and state.main_loop is not None:
                state.main_loop.call_soon_threadsafe(
                    state.schedule_runtime_task, _apply_startup_toggles, state, keys_changed,
                )


async def _apply_startup_toggles(state, keys_changed):
    import main
    if keys_changed:
        main.reinitialize_translator_compat()
    await main.set_mode_toggles(
        state, _toggle_status(config_only=True)['toggles'], retry_modes=keys_changed,
    )


@app.route('/api/modes/start', methods=['POST'])
def start_modes_route():
    """单独启动一个或多个模式（self / others）。服务没跑会自动拉起。"""
    data = request.json or {}
    modes = _sanitize_modes(data.get('modes'))
    if not modes:
        return jsonify({'success': False, 'message': 'modes is required'}), 400
    with _config_write_lock, _self_config_update():
        update_runtime_credentials(data.get('api_keys') or {})

    extra = {}
    if 'self' in modes:
        bypass_udp = (
            bool(data.get('bypass_osc_udp_port_check'))
            if 'bypass_osc_udp_port_check' in data
            else bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False))
        )
        if bool(getattr(config, 'OSC_COMPAT_MODE', False)):
            bypass_udp = True
        udp_status = None if bypass_udp else _osc_udp_port_status_payload()
        extra.update(udp_status or {})
        extra.update(_accelerator_window_warning_payload())
        extra.update(_vrchat_osc_warning_payload(udp_status))

    lifecycle = _get_service_lifecycle()
    if lifecycle == 'stopping':
        lifecycle = _wait_for_lifecycle({'stopped'}, 12.0)
    if lifecycle == 'stopping':
        return jsonify({'success': False, 'message': '服务正在停止，请稍后再试', 'lifecycle': lifecycle}), 409

    if lifecycle == 'stopped':
        with _config_write_lock:
            lifecycle = _get_service_lifecycle()
            if lifecycle == 'stopped':
                try:
                    _store_toggles(dict.fromkeys(SERVICE_MODES, False) | dict.fromkeys(modes, True))
                    config.bump_config_applied_at_ms()
                    _start_service_thread(modes)
                except Exception as exc:
                    return jsonify({'success': False, 'message': f'启动失败: {exc}'}), 500
                return jsonify({'success': True, 'lifecycle': 'starting', 'modes': modes,
                                'message': '服务启动中', **extra})

    if lifecycle == 'starting':
        with _pending_modes_lock:
            _pending_modes.update(modes)
        lifecycle = _wait_for_lifecycle({'running', 'stopped'}, 60.0)
        with _pending_modes_lock:
            _pending_modes.difference_update(modes)
        if lifecycle != 'running':
            return jsonify({'success': False, 'message': '服务没能启动，请看运行日志', 'lifecycle': lifecycle}), 409

    try:
        import main as main_module
        results = main_module.submit_mode_action('start', modes)
        with _config_write_lock:
            _store_toggles(dict.fromkeys(modes, True))
            config.bump_config_applied_at_ms()
    except Exception as e:
        return jsonify({'success': False, 'message': f'启动失败: {e}'}), 500
    failed = {m: msg for m, (ok, msg) in results.items() if not ok}
    return jsonify({
        'success': not failed,
        'lifecycle': _get_service_lifecycle(),
        'modes': modes,
        'results': {m: {'ok': ok, 'message': msg} for m, (ok, msg) in results.items()},
        'message': '；'.join(f'{m}: {msg}' for m, msg in failed.items()) or '已启动',
        **extra,
    })


@app.route('/api/modes/stop', methods=['POST'])
def stop_modes_route():
    """单独停止一个或多个模式。最后一个模式停掉后服务自动退出。"""
    data = request.json or {}
    modes = _sanitize_modes(data.get('modes'))
    if not modes:
        return jsonify({'success': False, 'message': 'modes is required'}), 400
    with _pending_modes_lock:
        _pending_modes.difference_update(modes)
    with _config_write_lock:
        _store_toggles(dict.fromkeys(modes, False))
        config.bump_config_applied_at_ms()
    lifecycle = _get_service_lifecycle()
    if lifecycle == 'stopped':
        return jsonify({'success': True, 'lifecycle': 'stopped', 'message': '未在运行'})
    if lifecycle == 'starting':
        lifecycle = _wait_for_lifecycle({'running', 'stopped'}, 60.0)
        if lifecycle == 'stopped':
            return jsonify({'success': True, 'lifecycle': 'stopped', 'message': '未在运行'})
    try:
        import main as main_module
        results = main_module.submit_mode_action('stop', modes)
    except Exception as e:
        return jsonify({'success': False, 'message': f'停止失败: {e}'}), 500
    failed = {mode: message for mode, (ok, message) in (results or {}).items() if not ok}
    if failed:
        return jsonify(success=False, lifecycle=_get_service_lifecycle(),
                       message='；'.join(failed.values()), modes=_snapshot_mode_status()), 409
    # 如果这是最后一个模式，服务会自己退出；等一下让状态落定
    _wait_for_lifecycle({'stopped', 'running'}, 12.0)
    return jsonify({'success': True, 'lifecycle': _get_service_lifecycle(), 'message': '已停止'})

@app.route('/api/subtitles', methods=['GET'])
def get_subtitles():
    """获取最新的一条字幕状态"""
    from app_state import get_state
    confirmation = self_confirm.payload(get_state())
    with _config_write_lock:
        reverse_enabled = _reverse_translation_enabled()
        applied_ms = int(getattr(config, 'CONFIG_APPLIED_AT_MS', 0) or 0)
    try:
        import sys
        if 'main' in sys.modules:
            import main as m
            if hasattr(m, 'subtitles_state'):
                state = getattr(m, '_compat_subtitles_state', lambda: m.subtitles_state)().copy()
                snapshot = _snapshot_service_status()
                state['running'] = snapshot['running']
                state['lifecycle'] = snapshot['lifecycle']
                state.update(_toggle_status())
                state['modes'] = _snapshot_mode_status()
                state['show_reverse_translation'] = state['reverse_translation_enabled'] = reverse_enabled
                state['target_language'] = config.TARGET_LANGUAGE
                state['others_target_language'] = (
                    canonicalize_output_language(
                        getattr(config, 'OTHERS_TARGET_LANGUAGE', None)
                    )
                    or canonicalize_output_language(getattr(config, 'TARGET_LANGUAGE', None))
                    or 'zh-CN'
                )
                state['config_applied_at_ms'] = applied_ms
                state['backend_boot_ms'] = int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0)
                live = get_state()
                others = getattr(live, 'others_subtitles_state', getattr(m, 'others_subtitles_state', None))
                if isinstance(others, dict):
                    state['others'] = {
                        'display': others.get('display', ''),
                        'ongoing': bool(others.get('ongoing', False)),
                        'lines': list(others.get('lines') or []),
                    }
                else:
                    state['others'] = {'display': '', 'ongoing': False, 'lines': []}
                state['others_status'] = _others_status(live, _snapshot_mode_status())
                state.update(confirmation)
                return jsonify(state)
    except Exception:
        pass

    return jsonify({
        **_toggle_status(),
        "modes": _snapshot_mode_status(),
        "original": "",
        "translated": "",
        "reverse_translated": "",
        "ongoing": False,
        "show_reverse_translation": reverse_enabled,
        "reverse_translation_enabled": reverse_enabled,
        "running": _snapshot_service_status()['running'],
        "lifecycle": _snapshot_service_status()['lifecycle'],
        "target_language": config.TARGET_LANGUAGE,
        "others_target_language": (
            canonicalize_output_language(getattr(config, 'OTHERS_TARGET_LANGUAGE', None))
            or canonicalize_output_language(getattr(config, 'TARGET_LANGUAGE', None))
            or 'zh-CN'
        ),
        "config_applied_at_ms": applied_ms,
        "backend_boot_ms": int(getattr(config, 'BACKEND_BOOT_MS', 0) or 0),
        "others": {"display": "", "ongoing": False, "lines": []},
        "others_status": _others_status(None, _snapshot_mode_status()),
        **confirmation,
    })


def _spatial_payload() -> dict:
    with _config_write_lock:
        return {'target_language': spatial_target_language(), 'ocr_provider': spatial_ocr_provider()}


def _apply_spatial_config(data):
    spatial, legacy = data.get('spatial'), data.get('screen_translation')
    for name, key, old_name, normalize in (
        ('SPATIAL_TARGET_LANGUAGE', 'target_language', 'SCREEN_TARGET_LANGUAGE',
         lambda value: canonicalize_output_language(value) or 'zh-CN'),
        ('SPATIAL_OCR_PROVIDER', 'ocr_provider', 'SPATIAL_OCR_PROVIDER',
         lambda value: 'local' if value == 'local' else 'cloud'),
        ('SCREEN_OCR_BASE_URL', 'ocr_base_url', 'SCREEN_OCR_BASE_URL', lambda value: str(value or '').strip()),
        ('SCREEN_OCR_MODEL', 'ocr_model', 'SCREEN_OCR_MODEL', lambda value: str(value or '').strip()),
        ('SCREEN_OCR_TIMEOUT', 'ocr_timeout', 'SCREEN_OCR_TIMEOUT', float),
    ):
        for section, field in ((spatial, key), (data, name), (legacy, key), (data, old_name)):
            if isinstance(section, dict) and field in section:
                value = normalize(section[field])
                if name == 'SCREEN_OCR_TIMEOUT' and (not math.isfinite(value) or value <= 0):
                    raise ValueError('invalid OCR timeout')
                setattr(config, name, value)
                break


def _is_local_same_origin_request():
    try:
        if not ipaddress.ip_address(request.remote_addr or '').is_loopback:
            return False
        host = urlsplit('//' + request.host)
        port = host.port
        if (host.hostname not in ('127.0.0.1', 'localhost', '::1') or host.username is not None
                or port == 0 or host.path or host.query or host.fragment):
            return False
        origin = request.headers.get('Origin')
        if origin is None:
            return request.headers.get('Sec-Fetch-Site', 'none') in ('none', 'same-origin')
        source = urlsplit(origin)
        default_port = 443 if request.scheme == 'https' else 80
        return (source.scheme == request.scheme and source.hostname == host.hostname
                and source.port != 0 and (source.port or default_port) == (port or default_port)
                and source.username is None and not (source.path or source.query or source.fragment))
    except ValueError:
        return False


def _read_self_action():
    if not _is_local_same_origin_request():
        return None, (jsonify(success=False, message='forbidden'), 403)
    if not request.is_json:
        return None, (jsonify(success=False, message='invalid_request'), 415)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (jsonify(success=False, message='invalid_request'), 400)
    return data, None


def _valid_self_version(identifier, revision):
    return (
        type(identifier) is str and len(identifier) == 32
        and all(char in '0123456789abcdef' for char in identifier)
        and type(revision) is int and 0 < revision < 2**53
    )


# Order draft action responses against snapshots already queued for VR over UDP.
_self_action_lock = threading.Lock()
_self_action_at = time.monotonic_ns()


def _set_self_confirm_mode(enabled, callback):
    if callback is not None:
        callback.set_confirm_mode(enabled)
    else:
        config.SELF_CONFIRM_BEFORE_SEND = enabled


def _pending_action(action, data):
    global _self_action_at
    from app_state import get_state
    pending_id, revision = data.get('pending_id'), data.get('revision')
    if not _valid_self_version(pending_id, revision):
        return jsonify(success=False, message='invalid_request'), 400
    with _self_action_lock:
        controller = self_confirm.controller(get_state())
        if not controller.pending_action(action, pending_id, revision):
            return jsonify(success=False, message='stale'), 409
        fields = controller.pending_payload()
        _self_action_at = time.monotonic_ns()
        action_at = _self_action_at
    return jsonify({'success': True, 'self': fields, 'self_action_at': action_at}), 202 if action == 'confirm' else 200


@app.route('/api/self-confirm/edit', methods=['POST'])
def self_confirm_edit_route():
    global _self_action_at
    from app_state import get_state

    data, error = _read_self_action()
    if error:
        return error
    op, text, count = data.get('op'), data.get('text'), data.get('count', 1)
    cursor = data.get('cursor')
    pending_id, revision = data.get('pending_id'), data.get('revision')
    invalid = jsonify(success=False, message='invalid_request'), 400
    if op not in ('append', 'insert', 'backspace', 'replace', 'clear'):
        return invalid
    if cursor is not None and (type(cursor) is not int or cursor < 0):
        return invalid
    if op in ('append', 'insert', 'replace'):
        if not isinstance(text, str) or len(text) > 4000 or (op != 'replace' and not text):
            return invalid
        try:
            text.encode('utf-8')
        except UnicodeEncodeError:
            return invalid
    if op == 'backspace' and (type(count) is not int or not 1 <= count <= 200):
        return invalid
    if (pending_id is not None or revision is not None) and not _valid_self_version(pending_id, revision):
        return invalid
    with _self_action_lock:
        controller = self_confirm.controller(get_state())
        ok, fields = controller.edit_pending(op, text=text, count=count, cursor=cursor,
                                             pending_id=pending_id, revision=revision)
        if not ok:
            return jsonify(success=False, message='stale'), 409
        _self_action_at = time.monotonic_ns()
        action_at = _self_action_at
    new_cursor = fields.pop('cursor')
    fields.pop('dictation_status', None)
    fields.pop('dictation_preview', None)
    return jsonify({'success': True, 'self': fields, 'cursor': new_cursor, 'self_action_at': action_at})


@app.route('/api/self-dictation/<any(start,stop,toggle):action>', methods=['POST'])
def self_dictation_route(action):
    global _self_action_at
    from app_state import get_state
    from main import self_dictation_action

    _, error = _read_self_action()
    if error:
        return error
    state = get_state()
    callback = getattr(state, 'recognition_callback', None)
    loop = getattr(state, 'main_loop', None)
    if (
        callback is None or state.mode_status.get('self') != 'running'
        or state.recognition_instance is None or loop is None or not loop.is_running()
    ):
        return jsonify(success=False, message='i18n:dictation.selfNotRunning'), 409
    if state.current_asr_backend == 'custom_audio':
        return jsonify(success=False, message='i18n:confirm.unsupported'), 409
    work = self_dictation_action(state, callback, action)
    try:
        future = asyncio.run_coroutine_threadsafe(work, loop)
    except RuntimeError:
        work.close()
        return jsonify(success=False, message='i18n:dictation.selfNotRunning'), 409
    try:
        fields = future.result(timeout=10)
    except FutureTimeout:
        return jsonify(success=False, message='i18n:confirm.error'), 504
    except FutureCancelled:
        return jsonify(success=False, message='i18n:dictation.selfNotRunning'), 409
    if fields is None:
        return jsonify(success=False, message='i18n:confirm.error'), 409
    with _self_action_lock:
        fields = callback.pending_payload()
        _self_action_at = time.monotonic_ns()
        action_at = _self_action_at
    return jsonify({'success': True, 'dictation_status': fields['dictation_status'],
                    'self': fields, 'self_action_at': action_at})


@app.route('/api/self-confirm/<any(confirm,clear,mode):action>', methods=['POST'])
def self_confirm_route(action):
    data, error = _read_self_action()
    if error:
        return error
    if action != 'mode':
        return _pending_action(action, data)
    enabled = data.get('enabled')
    if type(enabled) is not bool:
        return jsonify(success=False, message='invalid_request'), 400
    from app_state import get_state
    state = get_state()
    with _self_config_update():
        if enabled and not self_confirm.supported(state):
            return jsonify(success=False, message='unsupported'), 409
        _set_self_confirm_mode(enabled, state.recognition_callback if state else None)
        applied_ms = config.bump_config_applied_at_ms()
    return jsonify(success=True, self_confirm_mode=enabled, config_applied_at_ms=applied_ms)


@app.route('/api/reverse-translation/mode', methods=['POST'])
def reverse_translation_mode_route():
    if not _same_origin_request():
        return jsonify(success=False, message='forbidden'), 403
    data, error = _read_self_action()
    if error:
        return error
    enabled = data.get('enabled')
    if type(enabled) is not bool:
        return jsonify(success=False, message='invalid_request'), 400
    with _config_write_lock, _self_config_update():
        try:
            _save_reverse_translation_preference(enabled)
        except OSError:
            return jsonify(success=False, message='reverse.error'), 500
        config.ENABLE_REVERSE_TRANSLATION = enabled
        config.bump_config_applied_at_ms()
    import vr_bridge
    vr_bridge.request_update()
    return jsonify(success=True, enabled=enabled)


@app.route('/api/self-correction/undo', methods=['POST'])
def undo_self_correction():
    data, error = _read_self_action()
    if error:
        return error
    if data.get('target') == 'pending':
        return _pending_action('undo', data)
    utterance_id, revision = data.get('utterance_id'), data.get('revision')
    if not _valid_self_version(utterance_id, revision):
        return jsonify(success=False, message='invalid_request'), 400

    from app_state import get_state
    state = get_state()
    callback = state.recognition_callback if state is not None else None
    loop = callback.loop if callback is not None else None
    if loop is None or not loop.is_running():
        return jsonify(success=False, message='stale'), 409
    undo = callback.undo_correction(utterance_id, revision)
    try:
        future = asyncio.run_coroutine_threadsafe(undo, loop)
    except RuntimeError:
        undo.close()
        return jsonify(success=False, message='stale'), 409
    try:
        if not future.result(timeout=3):
            return jsonify(success=False, message='stale'), 409
    except FutureTimeout:
        future.cancel()
        return jsonify(success=False, message='timeout'), 504
    return jsonify(success=True)


@app.route('/api/vr/spatial-translate', methods=['POST'])
def vr_spatial_translate():
    deadline = time.monotonic() + REQUEST_TIMEOUT
    if not _is_local_same_origin_request():
        return _spatial_error(SpatialError('invalid_request', 403))
    if not request.is_json:
        return _spatial_error(SpatialError('invalid_request', 415))

    from vr_overlay.local_ocr import MAX_BATCH_BLOCKS, MAX_BATCH_CHARS, MAX_BLOCK_CHARS, MAX_BODY_BYTES

    try:
        if request.content_length is not None and request.content_length > MAX_IMAGE_BODY_BYTES:
            raise SpatialError('invalid_request', 413)
        raw = request.stream.read(MAX_IMAGE_BODY_BYTES + 1)
        if len(raw) > MAX_IMAGE_BODY_BYTES:
            raise SpatialError('invalid_request', 413)
        data = json.loads(raw)
    except SpatialError as exc:
        return _spatial_error(exc)
    except RequestEntityTooLarge:
        return _spatial_error(SpatialError('invalid_request', 413))
    except BadRequest:
        return _spatial_error(SpatialError('invalid_request', 400))
    except (ValueError, RecursionError):
        return _spatial_error(SpatialError('invalid_request', 413 if len(raw) > MAX_BODY_BYTES else 400))
    capture_id = data.get('capture_id') if isinstance(data, dict) else None
    if type(capture_id) is not int or not 0 < capture_id < 2**53:
        return _spatial_error(SpatialError('invalid_request', 400))
    if not config.SCREENSHOT_TRANSLATION_ENABLED:
        return _spatial_error(SpatialError('screenshot_disabled', 409), capture_id)

    image = None
    blocks = data.get('blocks')
    try:
        if 'blocks' in data:
            if len(raw) > MAX_BODY_BYTES:
                raise SpatialError('invalid_request', 413)
            if (any(key in data for key in ('image_b64', 'width', 'height'))
                    or not isinstance(blocks, list) or not 1 <= len(blocks) <= MAX_BATCH_BLOCKS
                    or any(not isinstance(block, str) or not 1 <= len(block) <= MAX_BLOCK_CHARS
                           or not block.strip() for block in blocks)
                    or sum(map(len, blocks)) > MAX_BATCH_CHARS):
                raise SpatialError('invalid_request', 400)
            try:
                for block in blocks:
                    block.encode('utf-8')
            except UnicodeEncodeError:
                raise SpatialError('invalid_request', 400) from None
        else:
            image = _spatial_image(data)
        future = spatial_runtime.submit(blocks=blocks, image=image, deadline=deadline)
        try:
            target, result = future.result(timeout=max(0, deadline - time.monotonic()))
        except FutureTimeout:
            future.cancel()
            raise SpatialError('deadline_exceeded', 504) from None
    except SpatialError as exc:
        return _spatial_error(exc, capture_id)
    except FutureCancelled:
        return _spatial_error(SpatialError('translator_not_ready', 409), capture_id)
    except Exception:
        return _spatial_error(SpatialError('translation_failed', 502), capture_id)
    if not config.SCREENSHOT_TRANSLATION_ENABLED:
        return _spatial_error(SpatialError('screenshot_disabled', 409), capture_id)
    return jsonify(capture_id=capture_id, target_lang=target, **result)


def _spatial_image(data):
    from PIL import Image

    encoded, width, height = data.get('image_b64'), data.get('width'), data.get('height')
    if not (isinstance(encoded, str) and encoded and type(width) is int and type(height) is int
            and 0 < width <= 2048 and 0 < height <= 2048 and width * height <= 4_000_000):
        raise SpatialError('invalid_request', 400)
    if len(encoded) > ((MAX_JPEG_BYTES + 2) // 3) * 4:
        raise SpatialError('invalid_request', 413)
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise SpatialError('invalid_request', 400) from None
    if len(decoded) > MAX_JPEG_BYTES:
        raise SpatialError('invalid_request', 413)
    if base64.b64encode(decoded).decode('ascii') != encoded:
        raise SpatialError('invalid_request', 400)
    try:
        with Image.open(BytesIO(decoded), formats=['JPEG']) as image:
            if image.format != 'JPEG' or image.size != (width, height):
                raise ValueError
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise SpatialError('invalid_request', 400) from None
    return encoded, width, height


def _spatial_error(error, capture_id=None):
    if capture_id is not None:
        app.logger.info('Spatial capture capture_id=%s http_status=%s error_code=%s',
                        capture_id, error.status, error.code)
    return jsonify(success=False, error_code=error.code, message=error.code), error.status


@app.route('/api/spatial-ocr-provider', methods=['POST'])
def set_spatial_ocr_provider():
    if not _is_local_same_origin_request():
        return _spatial_error(SpatialError('invalid_request', 403))
    if not request.is_json:
        return _spatial_error(SpatialError('invalid_request', 415))
    data = request.get_json(silent=True)
    provider = data.get('ocr_provider') if isinstance(data, dict) else None
    if provider not in ('cloud', 'local'):
        return _spatial_error(SpatialError('invalid_request', 400))
    with _config_write_lock:
        config.SPATIAL_OCR_PROVIDER = provider
        config.bump_config_applied_at_ms()
        spatial_runtime.invalidate()
    return jsonify(success=True, ocr_provider=provider)


@app.route('/api/spatial-target-language', methods=['POST'])
@app.route('/api/screen-target-language', methods=['POST'])
def set_spatial_target_language():
    """切换 VR 空间截图译文语言。"""
    try:
        data = request.json or {}
        lang = canonicalize_output_language(data.get('target_language'))
        if not lang:
            return jsonify({'success': False, 'message': 'target_language is required'}), 400
        with _config_write_lock:
            config.SPATIAL_TARGET_LANGUAGE = lang
            applied_ms = config.bump_config_applied_at_ms()
            spatial_runtime.invalidate()
        return jsonify({
            'success': True,
            'target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/target-language', methods=['POST'])
def set_target_language():
    """快速切换目标翻译语言（小面板快捷按钮）"""
    try:
        data = request.json or {}
        lang = (data.get('target_language') or '').strip()
        if not lang:
            return jsonify({'success': False, 'message': 'target_language is required'}), 400

        with _self_config_update():
            config.TARGET_LANGUAGE = lang
        applied_ms = config.bump_config_applied_at_ms()

        # 如果服务正在运行，热加载翻译器
        try:
            if _get_service_lifecycle() == 'running' and service_loop is not None:
                import main as main_module
                service_loop.call_soon_threadsafe(getattr(main_module, 'reinitialize_translator_compat', lambda: None))
        except Exception as e:
            print(f'Error notifying service to reload translator: {e}')

        return jsonify({
            'success': True,
            'target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/others-target-language', methods=['POST'])
def set_others_target_language():
    """他人悬浮窗快捷切换译文语言（不影响自我 OSC 目标语言）。"""
    try:
        data = request.json or {}
        lang = canonicalize_output_language(data.get('target_language'))
        if not lang:
            return jsonify({'success': False, 'message': 'target_language is required'}), 400

        config.OTHERS_TARGET_LANGUAGE = lang
        applied_ms = config.bump_config_applied_at_ms()
        return jsonify({
            'success': True,
            'target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/secondary-target-language', methods=['POST'])
def set_secondary_target_language():
    """设置第二目标翻译语言"""
    try:
        data = request.json or {}
        lang = data.get('secondary_target_language')
        if lang is not None:
            lang = str(lang).strip()
            if not lang:
                lang = None
        with _self_config_update():
            config.SECONDARY_TARGET_LANGUAGE = lang
        applied_ms = config.bump_config_applied_at_ms()
        try:
            if _get_service_lifecycle() == 'running' and service_loop is not None:
                import main as main_module
                service_loop.call_soon_threadsafe(getattr(main_module, 'reinitialize_translator_compat', lambda: None))
        except Exception as e:
            logging.error(f'Error notifying service to reload translator: {e}')
        return jsonify({
            'success': True,
            'secondary_target_language': lang,
            'config_applied_at_ms': applied_ms,
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/smart-target-status', methods=['GET'])
def get_smart_target_status():
    """获取智能目标语言选择器状态"""
    try:
        from app_state import get_smart_selector
        selector = get_smart_selector()
        enabled_primary = bool(getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False))
        enabled_secondary = bool(getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False))
        min_samples = int(getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 3))
        history_count = len(selector._history)
        active = enabled_primary and history_count >= min_samples
        enabled = enabled_primary or enabled_secondary
        active_languages = selector.select_target_language()
        return jsonify({
            'enabled': enabled,
            'history_count': history_count,
            'min_samples': min_samples,
            'active': active,
            'active_languages': active_languages,
            'recent_languages': list(selector._history),
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/smart-target-reset', methods=['POST'])
def reset_smart_target():
    """重置智能目标语言选择器历史记录"""
    try:
        from app_state import get_smart_selector
        get_smart_selector().clear_history()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/panel', methods=['GET'])
def panel():
    """渲染迷你面板"""
    import ui_locale
    return render_template('panel.html', ui_language=ui_locale.current_ui_language())

@app.route('/api/open-panel', methods=['POST'])
def open_panel():
    """打开迷你面板窗口（默认集成版 unified，兼容 self / others）。"""
    try:
        data = request.json or {}
        api_keys = data.get('api_keys', {})
        with _config_write_lock, _self_config_update():
            update_runtime_credentials(api_keys)
        ok, role = _launch_desktop_panel_from_options(data)
        if not ok:
            return jsonify({"success": False, "error": "启动面板进程失败"}), 500
        with _config_write_lock:
            config.DESKTOP_OVERLAY_ENABLED = True
            applied_ms = config.bump_config_applied_at_ms()
        return jsonify({
            "success": True,
            "enabled": True,
            "role": role,
            "config_applied_at_ms": applied_ms,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/panel-status', methods=['GET'])
def panel_status_route():
    """查询迷你面板进程状态。"""
    try:
        from panel_launcher import has_running_panel, panel_count, running_roles
        return jsonify({
            'success': True,
            'running': has_running_panel(),
            'count': panel_count(),
            'roles': sorted(running_roles()),
            'enabled': _desktop_overlay_enabled(),
        })
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/close-panel', methods=['POST'])
@app.route('/api/panel-close', methods=['POST'])
def panel_close_route():
    """关闭指定角色或全部桌面悬浮窗进程。"""
    try:
        data = request.get_json(silent=True) or {}
        role = str(data.get('role') or '').strip().lower() if isinstance(data, dict) else ''
        from panel_launcher import close_all_panels, close_panel, has_running_panel
        if role in {'self', 'others'}:
            closed = 1 if close_panel(role) else 0
        else:
            closed = close_all_panels()
        still_running = has_running_panel()
        with _config_write_lock:
            if not still_running or role in {'', 'unified'}:
                config.DESKTOP_OVERLAY_ENABLED = False
            applied_ms = config.bump_config_applied_at_ms()
        return jsonify({
            'success': True,
            'closed': closed,
            'enabled': _desktop_overlay_enabled(),
            'config_applied_at_ms': applied_ms,
        })
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/desktop/snip', methods=['POST'])
def desktop_snip_route():
    """触发桌面端拉框选区截屏翻译（调用原生 Qt 选区窗口）。"""
    if not bool(getattr(config, 'SCREENSHOT_TRANSLATION_ENABLED', True)):
        return jsonify({'success': False, 'message': '截屏翻译开关已关闭'}), 409
    handler = _desktop_snip_handler
    if not callable(handler):
        return jsonify({'success': False, 'message': '当前未运行桌面原生界面，无法拉框截图'}), 503
    try:
        ok = handler()
        if ok is False:
            return jsonify({'success': False, 'message': '截图选区未能启动'}), 500
        return jsonify({'success': True})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/desktop/snip-translate', methods=['POST'])
def desktop_snip_translate_route():
    """直接对裁剪后的桌面选区图像执行云/本地 OCR 与原位翻译。"""
    if not bool(getattr(config, 'SCREENSHOT_TRANSLATION_ENABLED', True)):
        return jsonify({'success': False, 'error_code': 'disabled', 'message': '截屏翻译开关已关闭'}), 409
    data = request.get_json(silent=True) or {}
    image_b64 = str(data.get('image_b64') or '').strip()
    if not image_b64:
        return jsonify({'success': False, 'error_code': 'invalid_image', 'message': '缺少图像数据'}), 400
    try:
        import base64
        from io import BytesIO
        from PIL import Image
        from desktop_snip import translate_desktop_snip

        raw = base64.b64decode(image_b64, validate=True)
        if len(raw) > 4 * 1024 * 1024:
            return jsonify({'success': False, 'error_code': 'image_too_large', 'message': '图像过大'}), 413
        img = Image.open(BytesIO(raw)).convert('RGB')
        result = translate_desktop_snip(img, spatial_runtime)
        status_code = 200 if result.get('success') else 502
        return jsonify(result), status_code
    except Exception as exc:
        return jsonify({'success': False, 'error_code': 'invalid_image', 'message': str(exc)}), 400


@app.route('/api/audio/mic-level', methods=['GET'])
def mic_level_route():
    from app_state import get_state
    from audio_preprocess import idle_mic_meter

    processor = None
    if _snapshot_mode_status().get('self') == 'running':
        processor = getattr(get_state(), 'audio_processor', None)
    return jsonify(processor.meter_snapshot() if processor is not None else idle_mic_meter())


@app.route('/api/audio/input-devices', methods=['GET'])
def list_input_devices():
    """列出可选的麦克风。

    选项的值是设备 ID（Windows 上是 WASAPI 端点 ID），和自我模式录音时
    按 config.MIC_DEVICE_ID 找麦克风用的是同一套，不能用 PyAudio 的序号。
    """
    selected_id = getattr(config, 'MIC_DEVICE_ID', None)
    try:
        from audio_devices import audio_devices
        def enumerate_devices():
            with hold_portaudio("list_input_devices"):
                return audio_devices.list_inputs()

        data = _input_devices_probe.read(audio_devices, enumerate_devices)
        if data is None:
            return jsonify(devices=[], selected_id=selected_id, pending=True), 202
        listed = [d for d in data.get('devices', []) if d.get('id')]
        default_id = data.get('default_id')
        if default_id is None and data.get('default_index') is not None:
            default_id = next((d['id'] for d in listed if d.get('index') == data['default_index']), None)
        devices = [{
            'id': d['id'],
            'name': d.get('name') or '',
            'max_input_channels': d.get('max_input_channels', 0),
            'label_suffix': d.get('label_suffix') or '',
        } for d in listed]
        return jsonify({
            'devices': devices,
            'default_id': default_id,
            'default_name': data.get('default_name'),
            'selected_id': selected_id,
            # 选「系统默认」时，录音会自己跟着系统默认麦克风换，不用重启服务
            'follows_default': bool(getattr(audio_devices, 'supports_hotplug', False)),
        })
    except Exception as e:
        return jsonify({'devices': [], 'default_id': None, 'default_name': None,
                        'selected_id': selected_id, 'error': str(e)}), 500


@app.route('/api/udp-port-check', methods=['GET'])
def udp_port_check():
    """独立接口：检测本机 VRChat OSC 所用 UDP 端口是否被非 VRChat 进程占用。"""
    return jsonify({'success': True, **_osc_udp_port_status_payload()})


def _request_service_stop(*, running_only=False):
    with _service_control_lock, service_status_lock:
        lifecycle = _get_service_lifecycle()
        thread = service_thread
        if lifecycle == 'stopped' or (running_only and lifecycle != 'running'):
            return lifecycle, thread
        if lifecycle != 'stopping':
            _set_service_status(lifecycle='stopping', recognition_active=False)
            if stop_event is not None and service_loop is not None:
                service_loop.call_soon_threadsafe(stop_event.set)
        return lifecycle, thread


@app.route('/api/service/stop', methods=['POST'])
def stop_service():
    """停止服务"""
    lifecycle, thread = _request_service_stop()
    if lifecycle == 'stopped':
        return jsonify(success=False, message_id='msg.serviceNotRunning', message='服务未运行')
    if lifecycle != 'stopping' and thread is not None:
        thread.join(timeout=10)
    if thread is not None and thread.is_alive():
        return jsonify(success=True, message_id='msg.serviceStopping', message='服务正在停止',
                       lifecycle='stopping')
    return jsonify(success=True, message_id='msg.serviceStopped', message='服务已停止', lifecycle='stopped')


@app.route('/api/service/restart', methods=['POST'])
def restart_service():
    """重启服务"""
    if _get_service_lifecycle() != 'running':
        return jsonify(success=False, message_id='msg.noRestartNeeded', message='服务未运行，无需重启')

    udp_status = None
    if (
        not bool(getattr(config, 'BYPASS_OSC_UDP_PORT_CHECK', False))
        and not bool(getattr(config, 'OSC_COMPAT_MODE', False))
    ):
        udp_status = _osc_udp_port_status_payload()

    try:
        from app_state import get_state
        state = get_state()
        keep_service_warm = bool(getattr(state, 'keep_alive_when_all_stopped', False))
        modes = tuple(mode for mode in SERVICE_MODES if getattr(state, f'{mode}_enabled', False))
        lifecycle, thread = _request_service_stop(running_only=True)
        if lifecycle != 'running':
            return jsonify(success=False, lifecycle=lifecycle, message='服务状态已变化，请稍后再试'), 409
        if thread is not None:
            thread.join(timeout=10)
            if thread.is_alive():
                return jsonify(success=False, lifecycle='stopping', message='服务正在停止，请稍后再试'), 409
        _start_service_thread(modes, keep_service_warm=keep_service_warm)
        return jsonify({
            'success': True,
            'message_id': 'msg.serviceRestarted',
            'lifecycle': 'starting',
            'message': '服务已重启',
            **(udp_status or {}),
            **_vrchat_osc_warning_payload(udp_status),
        })
    except Exception as exc:
        print(f'Error restarting service: {exc}')
        return jsonify(success=False, message_id='msg.restartFailed', message='重启失败'), 500


@app.route('/api/config/defaults', methods=['GET'])
def get_defaults():
    """获取默认配置"""
    defaults = config.get_default_ui_config()
    defaults['features'] = _get_feature_flags()
    defaults['local_asr'] = (
        {
            'engine': 'sensevoice',
            'incremental_asr': True,
            'interim_interval': 2.0,
        }
        if is_local_asr_ui_enabled()
        else None
    )
    return jsonify(defaults)


@app.route('/api/check-api-key', methods=['POST'])
def check_api_key():
    """检查API Key是否有效"""
    try:
        data = request.json
        api_key = data.get('api_key', '').strip()

        if not api_key:
            return jsonify({'valid': False, 'message_id': 'msg.enterDashscopeKey', 'message': '请输入 DashScope API Key'})

        # 检查API Key格式
        if not api_key.startswith('sk-'):
            return jsonify({'valid': False, 'message_id': 'msg.invalidKeyFormat', 'message': 'API Key 格式无效（应以 sk- 开头）'})

        # 检查API Key是否是占位符
        if api_key == '<your-dashscope-api-key>':
            return jsonify({'valid': False, 'message_id': 'msg.replacePlaceholder', 'message': '请替换占位符为真实的 API Key'})

        config.DASHSCOPE_API_KEY = api_key

        return jsonify({'valid': True, 'message_id': 'msg.keyFormatValid', 'message': 'API Key 格式有效'})
    except Exception as e:
        print(f'Error checking API key: {e}')
        return jsonify({'valid': False, 'message_id': 'msg.checkFailed', 'message': '检查失败'}), 500


# ============================================================================
# 自定义 API + 预设路由
# ============================================================================
@app.route('/api/presets', methods=['GET'])
def list_presets_route():
    """列出所有已保存的预设（仅名称与时间戳，不含 values）。"""
    from presets import list_presets
    return jsonify({'success': True, 'presets': list_presets()})


@app.route('/api/presets', methods=['POST'])
def save_preset_route():
    """把当前可序列化配置保存为命名预设。"""
    try:
        body = request.get_json(force=True, silent=True) or {}
        name = (body.get('name') or '').strip()
        values = body.get('values') or {}
        if not name:
            return jsonify({'success': False, 'message': '预设名不能为空'}), 400

        from presets import save_preset, snapshot_current_to_preset_dict
        # values 是从前端直接发来的字典，按白名单裁剪
        sanitized = snapshot_current_to_preset_dict(values)
        result = save_preset(name, sanitized)
        return jsonify({'success': True, **result})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/presets/<name>', methods=['GET'])
def load_preset_route(name):
    """按名称读取预设的全部字段值。"""
    from presets import load_preset
    values = load_preset(name)
    if values is None:
        return jsonify({'success': False, 'message': '预设不存在'}), 404
    return jsonify({'success': True, 'name': name, 'values': values})


@app.route('/api/presets/<name>', methods=['DELETE'])
def delete_preset_route(name):
    """按名称删除预设。"""
    from presets import delete_preset
    deleted = delete_preset(name)
    return jsonify({'success': True, 'deleted': deleted})


@app.route('/api/presets/export', methods=['GET'])
def export_presets_route():
    """导出全部预设为 JSON 数据（含完整 values），供前端下载为文件。"""
    try:
        from presets import export_presets
        data = export_presets()
        # 文件名由前端根据当前时间生成
        return jsonify({'success': True, 'data': data, 'count': len(data.get('presets') or [])})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/presets/import', methods=['POST'])
def import_presets_route():
    """从 JSON 数据导入预设，合并进本地 presets.json（同名覆盖）。"""
    try:
        body = request.get_json(force=True, silent=True) or {}
        data = body.get('data')
        overwrite = bool(body.get('overwrite', True))
        if not isinstance(data, dict):
            return jsonify({'success': False, 'message': '预设文件内容无效'}), 400

        from presets import import_presets
        result = import_presets(data, overwrite=overwrite)
        return jsonify({'success': True, **result})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


def _api_test_silent_wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    import io
    import wave
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x00\x00' * int(seconds * rate))
    return out.getvalue()


def _test_spatial_ocr(body):
    deadline = time.monotonic() + REQUEST_TIMEOUT
    overrides = {}
    for field, name in (('base_url', 'base_url'), ('model', 'model'), ('api_key', 'key'),
                        ('dashscope_key', 'dashscope_key'), ('mode', 'mode')):
        if field in body:
            if not isinstance(body[field], str):
                return _spatial_error(SpatialError('invalid_request', 400))
            overrides[name] = body[field]
    reply, box_count, status = '', 0, None
    error_code = None
    try:
        future = spatial_runtime.submit_probe(overrides, deadline)
        try:
            status, items = future.result(timeout=max(0, deadline - time.monotonic()))
        except FutureTimeout:
            future.cancel()
            raise SpatialError('deadline_exceeded', 504) from None
        box_count = sum(item.quad is not None for item in items)
        combined = ' '.join(item.text for item in items)
        if OCR_PROBE_TEXT.replace(' ', '') in ''.join(combined.upper().split()):
            reply = OCR_PROBE_TEXT
        else:
            error_code = 'ocr_probe_mismatch'
    except SpatialError as exc:
        status, error_code = exc.upstream_status, exc.code
    except Exception:
        error_code = 'ocr_upstream_failed'
    return jsonify(
        success=error_code is None, kind='ocr', status_code=status, reply=reply,
        expected=OCR_PROBE_TEXT, has_boxes=bool(box_count), box_count=box_count,
        error_code=error_code,
    )


@app.route('/api/custom-api/test', methods=['POST'])
def test_custom_api_route():
    """测「API 配置」里一项接口能不能用。

    kind=asr：发半秒静音到 /audio/transcriptions（以前也发 /chat/completions，Whisper 模型必然报错）；kind=llm：发一句 ping。
    """
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    try:
        body = request.get_json(force=True, silent=True) or {}
        if not isinstance(body, dict):
            return jsonify(success=False, message='invalid_request'), 400
        kind = str(body.get('kind') or 'llm').strip().lower()
        if kind == 'ocr':
            if not _is_local_same_origin_request():
                return _spatial_error(SpatialError('invalid_request', 403))
            return _test_spatial_ocr(body)
        if kind not in ('asr', 'llm'):
            return jsonify(success=False, message='unsupported API test kind'), 400
        base_url = (body.get('base_url') or '').strip()
        api_key = (body.get('api_key') or '').strip()
        model = (body.get('model') or '').strip()
        if not base_url or not api_key or not model:
            return jsonify({'success': False, 'message': '缺少 API 地址、Key 或模型名'}), 400

        import requests
        from proxy_detector import refresh_system_proxy_env
        refresh_system_proxy_env()
        base = base_url.rstrip('/')
        auth = {'Authorization': f'Bearer {api_key}'}
        realtime = False
        if kind == 'asr':
            from speech_recognizers.custom_openai_speech_recognizer import (
                is_dashscope_url, normalize_dashscope_url, transcribe_via_chat,
            )
            base = normalize_dashscope_url(base).rstrip('/')
            realtime = is_dashscope_url(base) and any(w in model.lower() for w in ('streaming', 'realtime'))
            resp = None
            if realtime:
                # 实时流式模型没有 HTTP 接口，启动时走百炼实时识别；这里只验一下 Key
                resp = requests.get(base + '/models', headers=auth, timeout=15)
            elif not is_dashscope_url(base):
                resp = requests.post(
                    base + '/audio/transcriptions',
                    headers=auth,
                    files={'file': ('probe.wav', _api_test_silent_wav(), 'audio/wav')},
                    data={'model': model},
                    timeout=20,
                )
            if not realtime and (resp is None or resp.status_code == 404):
                # 百炼兼容模式等没有 /audio/transcriptions：和识别时一样改走 /chat/completions 的音频输入
                resp, _ = transcribe_via_chat(base, api_key, model, _api_test_silent_wav(), timeout=20)
        else:
            resp = requests.post(
                base + '/chat/completions',
                headers={**auth, 'Content-Type': 'application/json'},
                json={
                    'model': model,
                    'messages': [{'role': 'user', 'content': 'ping'}],
                    'max_tokens': 5,
                },
                timeout=10,
            )
        ok = resp.status_code < 400
        return jsonify({
            'success': ok,
            'kind': kind,
            'realtime': realtime,
            'status_code': resp.status_code,
            'snippet': '' if ok else (resp.text or '')[:200],
        })
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


# ============================================================================
# VRChat 麦克风状态
# ============================================================================
@app.route('/api/vrchat-mic-status', methods=['GET'])
@app.route('/api/vrchat/mic-status', methods=['GET'])
def vrchat_mic_status_route():
    """获取 VRChat 麦克风状态（检测 + 运行态）。"""
    try:
        from app_state import get_state
        from osc_manager import osc_manager
        from vrchat_detector import get_mic_status

        detection_enabled = bool(getattr(config, 'VRCHAT_MIC_DETECTION_ENABLED', True))
        user_open = getattr(config, 'VRCHAT_MIC_USER_OPEN', None)
        mute_value = osc_manager.last_mute_value
        state = get_state()
        sample = getattr(state, 'vrchat_mic_snapshot', None)

        def detect():
            status = get_mic_status(user_assumed_open=user_open, has_user_override=user_open is not None,
                                    pushed_mute_self=mute_value)
            return time.time(), status.to_dict()

        if sample is not None and sample[:2] == (user_open, mute_value) and time.time() - sample[2] < 5.0:
            checked_at, raw = sample[2:]
        else:
            cached = _vrchat_mic_probe.read((get_mic_status, user_open, mute_value), detect)
            if cached is None:
                return jsonify(pending=True), 202
            checked_at, raw = cached

        data = dict(raw)
        sync = bool(config.SYNC_VRC_MIC_STATE)
        live_open = getattr(state, 'vrchat_mic_open', None) if sync else True
        live_detail = getattr(state, 'vrchat_mic_detail', '') if sync else ''
        if live_open is not None:
            data['live_open'] = live_open
        if live_detail:
            data['live_detail'] = live_detail
        data.update(
            sync_vrc_mic_state=sync, enable_mic_control=sync, detection_enabled=detection_enabled,
            user_open=user_open, has_user_override=user_open is not None,
            checked_at=getattr(state, 'vrchat_mic_checked_at', None) or checked_at,
        )
        return jsonify(data)
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/vrchat/mic-setting', methods=['POST'])
def vrchat_mic_setting_route():
    """更新 VRChat 麦克风检测设置。"""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(success=False, message='Expected a JSON object'), 400
    try:
        with _config_write_lock:
            sync = _mic_sync_setting(body, {})
            before = (config.SYNC_VRC_MIC_STATE, config.VRCHAT_MIC_DETECTION_ENABLED, config.VRCHAT_MIC_USER_OPEN)
            config.set_vrc_mic_sync(sync)
            if 'detection_enabled' in body:
                config.VRCHAT_MIC_DETECTION_ENABLED = bool(body['detection_enabled'])
            if 'user_open' in body:
                v = body['user_open']
                config.VRCHAT_MIC_USER_OPEN = v if type(v) is bool else None
            after = (sync, config.VRCHAT_MIC_DETECTION_ENABLED, config.VRCHAT_MIC_USER_OPEN)
            config.bump_config_applied_at_ms()
            if before != after and _get_service_lifecycle() == 'running':
                import main as main_module
                main_module.submit_runtime_action(main_module.apply_vrc_mic_sync)
        return jsonify({
            'success': True,
            'sync_vrc_mic_state': sync,
            'enable_mic_control': sync,
            'config_applied_at_ms': config.CONFIG_APPLIED_AT_MS,
            'detection_enabled': bool(config.VRCHAT_MIC_DETECTION_ENABLED),
            'user_open': config.VRCHAT_MIC_USER_OPEN,
        })
    except ValueError as exc:
        return jsonify({'success': False, 'message': str(exc)}), 400
    except Exception:
        return jsonify({'success': False, 'message': '无法更新 VRChat 麦克风同步'}), 503


@app.route('/api/logs', methods=['GET'])
def get_logs_route():
    """返回进程内日志缓冲（最新在前）。"""
    try:
        from log_buffer import get_logs, install as install_log_buffer
        install_log_buffer()
        limit = request.args.get('limit', type=int)
        after_ts = request.args.get('after_ts', type=float)
        logs = get_logs(limit=limit or 500, after_ts=after_ts)
        return jsonify({'success': True, 'logs': logs})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


@app.route('/api/logs/clear', methods=['POST'])
def clear_logs_route():
    """清空进程内日志缓冲。"""
    try:
        from log_buffer import clear, install as install_log_buffer
        install_log_buffer()
        clear()
        return jsonify({'success': True})
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500


# ===================== VR 附属程序（SteamVR 手腕显示） =====================

def _normalize_display_mode(value) -> str:
    return 'vr' if str(value or '').strip().lower() == 'vr' else 'desktop'


def _desktop_overlay_enabled() -> bool:
    return bool(getattr(config, 'DESKTOP_OVERLAY_ENABLED', True))


def _vr_overlay_enabled() -> bool:
    return bool(getattr(config, 'VR_OVERLAY_ENABLED', True))


_desktop_snip_handler = None
_desktop_hotkey_handler = None
_startup_overlays_lock = threading.Lock()
_startup_overlays_done = False


def set_desktop_snip_handler(handler) -> None:
    global _desktop_snip_handler
    _desktop_snip_handler = handler


def set_desktop_hotkey_handler(handler) -> None:
    global _desktop_hotkey_handler
    _desktop_hotkey_handler = handler


def _notify_desktop_hotkey_changed(hotkey: str) -> None:
    handler = _desktop_hotkey_handler
    if callable(handler):
        try:
            handler(hotkey)
        except Exception as exc:
            print(f'[desktop-snip] 更新热键失败: {exc!r}')


def _parse_panel_launch_options(data: dict) -> dict:
    data = data if isinstance(data, dict) else {}
    floating_mode = bool(data.get('floating_mode', True))
    quick_language_settings = data.get('quick_language_settings') or {}
    quick_lang_defaults = ['en', 'zh-CN', 'ja', 'ko']
    raw_quick_langs = quick_language_settings.get('languages')
    panel_quick_langs = []
    for index, fallback in enumerate(quick_lang_defaults):
        value = fallback
        if isinstance(raw_quick_langs, list) and index < len(raw_quick_langs):
            candidate = str(raw_quick_langs[index]).strip()
            if candidate:
                value = candidate
        panel_quick_langs.append(value)

    raw_quick_lang_enabled = quick_language_settings.get('enabled', True)
    if isinstance(raw_quick_lang_enabled, str):
        quick_lang_enabled = raw_quick_lang_enabled.strip().lower() not in {'', '0', 'false', 'no', 'off'}
    else:
        quick_lang_enabled = bool(raw_quick_lang_enabled)

    role = str(data.get('role') or 'unified').strip().lower()
    if role not in {'unified', 'self', 'others'}:
        role = 'unified'
    return {
        'floating_mode': floating_mode,
        'quick_lang_enabled': quick_lang_enabled,
        'quick_langs': panel_quick_langs,
        'role': role,
    }


def _launch_desktop_panel_from_options(data: dict) -> tuple[bool, str]:
    from panel_launcher import PANEL_WINDOW_Y, launch_panel
    opts = _parse_panel_launch_options(data)
    role = opts['role']
    ok = launch_panel(
        floating_mode=opts['floating_mode'],
        reverse_enabled=bool(getattr(config, 'ENABLE_REVERSE_TRANSLATION', False)) if role in {'unified', 'self'} else False,
        panel_width=int(getattr(config, 'PANEL_WIDTH', 600)),
        quick_lang_enabled=opts['quick_lang_enabled'],
        quick_langs=opts['quick_langs'],
        role=role,
        window_x=80,
        window_y=PANEL_WINDOW_Y[role],
    )
    return bool(ok), role


def _ensure_vr_overlay_launched() -> dict:
    """安全拉起 VR 附属程序（--manual：绝不主动启动 SteamVR）。"""
    import subprocess
    import vr_bridge
    if vr_bridge.overlay_status()['connected']:
        return {'success': True, 'already_running': True, 'message': 'VR 附属程序已在运行'}
    command = _vr_overlay_command()
    if not os.path.exists(command[-1]):
        return {'success': False, 'message': f'找不到 {command[-1]}'}
    cwd = os.path.dirname(command[0]) if getattr(sys, 'frozen', False) else PROJECT_ROOT_FOR_VR
    try:
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        subprocess.Popen(command + ['--manual'], cwd=cwd, creationflags=flags, close_fds=True)
    except Exception as exc:
        return {'success': False, 'message': f'启动失败: {exc}'}
    return {'success': True, 'launched': True, 'message': '已启动 VR 附属程序；SteamVR 没开时它会等 SteamVR 启动'}


def _auto_launch_startup_overlays(panel_options: dict, *, force: bool = False) -> dict:
    """应用启动同步完成后，自动同时开启桌面集成悬浮窗与 VR 内悬浮窗（默认双开）。"""
    global _startup_overlays_done
    if not force and os.environ.get('PYTEST_CURRENT_TEST'):
        return {'skipped': True}
    with _startup_overlays_lock:
        if not force and _startup_overlays_done:
            return {'already_done': True}
        _startup_overlays_done = True
    launched = {'desktop': False, 'vr': False}
    if _desktop_overlay_enabled():
        try:
            from panel_launcher import has_running_panel
            if not has_running_panel():
                ok, _ = _launch_desktop_panel_from_options(panel_options)
                launched['desktop'] = ok
        except Exception as exc:
            print(f'[startup] 自动开启桌面悬浮窗失败: {exc!r}')
    if _vr_overlay_enabled():
        try:
            res = _ensure_vr_overlay_launched()
            launched['vr'] = bool(res.get('success'))
        except Exception as exc:
            print(f'[startup] 自动开启 VR 悬浮窗失败: {exc!r}')
    return launched


# 给 VR 附属程序的命令（现在只有「手腕卡片显示什么」）。跟着状态一起推，附属程序按 seq 只做一次；
# seq 用毫秒时间，主程序重启后也比附属程序记下的大。只推最近 VR_COMMAND_TTL 秒的。
VR_COMMAND_TTL = 15.0
VR_WRIST_SIDES = ('left', 'right', 'both')
VR_WRIST_CONTENTS = ('others', 'self', 'off')
_vr_commands: list = []
_vr_commands_lock = threading.Lock()


def _queue_vr_command(command: dict) -> dict:
    from vr_overlay import settings as vr_settings

    with _vr_commands_lock:
        now = time.time()
        seq = int(now * 1000)
        if _vr_commands and seq <= _vr_commands[-1]['seq']:
            seq = _vr_commands[-1]['seq'] + 1
        item = dict(command, seq=seq, at=now, overlay_reset_version=vr_settings.read_overlay_reset_version())
        _vr_commands.append(item)
        del _vr_commands[:-8]
    return item


def _vr_command_snapshot() -> dict:
    from vr_overlay import settings as vr_settings

    with _vr_commands_lock:
        version = vr_settings.read_overlay_reset_version()
        cutoff = time.time() - VR_COMMAND_TTL
        return {
            'overlay_reset_version': version,
            'commands': [{k: v for k, v in command.items() if k not in ('at', 'overlay_reset_version')}
                         for command in _vr_commands
                         if command['at'] >= cutoff and command['overlay_reset_version'] == version],
        }


@app.route('/api/vr/wrist', methods=['POST'])
def vr_wrist_route():
    """设置 VR 手腕卡片显示什么（语音控制插件用）：{"side": left/right/both, "content": others/self/off}。"""
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    data = request.get_json(silent=True) or {}
    side = str(data.get('side') or '').strip().lower()
    content = str(data.get('content') or '').strip().lower()
    if side not in VR_WRIST_SIDES or content not in VR_WRIST_CONTENTS:
        return jsonify({'success': False, 'message': 'side / content 不对'}), 400
    item = _queue_vr_command({'kind': 'wrist', 'side': side, 'content': content})
    import vr_bridge
    status = vr_bridge.overlay_status()
    return jsonify({
        'success': True,
        'seq': item['seq'],
        'display_mode': _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop')),
        'overlay_connected': bool(status.get('connected')),
    })


@app.post('/api/vr/reset-overlay-position')
def vr_reset_overlay_position_route():
    if not _is_local_same_origin_request():
        return jsonify(success=False, error_code='forbidden'), 403
    import vr_bridge
    from vr_overlay import settings as vr_settings

    try:
        with _vr_commands_lock:
            version = vr_settings.Settings(vr_settings.SETTINGS_PATH).reset_overlay_position()
    except (OSError, ValueError):
        app.logger.exception('Unable to save the VR overlay position reset')
        return jsonify(success=False, error_code='overlay_reset_write_failed'), 500
    status = 'pending' if _vr_overlay_enabled() and vr_bridge.overlay_status()['ready'] else 'saved'
    return jsonify(success=True, status=status, overlay_reset_version=version)


def _vr_payload() -> dict:
    """推给 VR 附属程序的完整状态（vr_bridge 每 150ms 取一次）。"""
    import sys as _sys
    m = _sys.modules.get('main')
    self_state = (
        getattr(m, '_compat_subtitles_state', lambda: getattr(m, 'subtitles_state', {}))().copy()
        if m else {}
    )
    others_state = dict(getattr(m, 'others_subtitles_state', None) or {}) if m else {}
    mic_open = None
    app_state = None
    try:
        from app_state import get_state
        app_state = get_state()
        if app_state is not None:
            mic_open = getattr(app_state, 'vrchat_mic_open', None)
            others_state = getattr(app_state, 'others_subtitles_state', others_state)
    except Exception:
        pass
    others_lines = []
    for item in list(others_state.get('lines') or [])[-6:]:
        others_lines.append({
            'speaker': item.get('speaker', '?'),
            'original': item.get('original', ''),
            'lang': item.get('lang', ''),
            'translated': item.get('translated', ''),
            'ts': item.get('ts'),   # VR 附属程序靠它攒历史（手腕卡片能往回翻）
        })
    with _self_action_lock:
        confirmation = self_confirm.payload(app_state)
        action_at = _self_action_at
    with _config_write_lock:
        vr_enabled = _vr_overlay_enabled()
        reverse_enabled = _reverse_translation_enabled()
        applied_ms = config.CONFIG_APPLIED_AT_MS
        vr_commands = _vr_command_snapshot()
    return {
        **confirmation,
        **_toggle_status(app_state),
        'self_action_at': action_at,
        'config_applied_at_ms': applied_ms,
        'v': 1,
        'ui_language': __import__('ui_locale').current_ui_language(),
        'display_mode': _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop')),
        'vr_overlay_enabled': vr_enabled,
        'reverse_translation_enabled': reverse_enabled,
        'lifecycle': _get_service_lifecycle(),
        'modes': _snapshot_mode_status(),
        'self': {
            **confirmation['self'],
            'original': self_state.get('original', ''),
            'translated': self_state.get('translated', ''),
            'ongoing': bool(self_state.get('ongoing', False)),
            'target_language': config.TARGET_LANGUAGE,
            'mic_open': mic_open if config.SYNC_VRC_MIC_STATE else True,
            'reverse_translated': self_state.get('reverse_translated', ''),
        },
        'others': {
            'lines': others_lines,
            'ongoing': bool(others_state.get('ongoing', False)),
            'target_language': (
                canonicalize_output_language(getattr(config, 'OTHERS_TARGET_LANGUAGE', None))
                or canonicalize_output_language(getattr(config, 'TARGET_LANGUAGE', None))
                or 'zh-CN'
            ),
        },
        'spatial': _spatial_payload(),
        **vr_commands,
    }


def _vr_overlay_script() -> str:
    return os.path.join(PROJECT_ROOT_FOR_VR, 'vr_overlay', 'main.py')


PROJECT_ROOT_FOR_VR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _vr_overlay_command() -> list:
    """启动附属程序的命令。安装版用 exe 旁边的 GanlanTranslateVR.exe。"""
    if getattr(sys, 'frozen', False):
        return [os.path.join(os.path.dirname(sys.executable), 'GanlanTranslateVR.exe')]
    return [_pythonw_executable(), _vr_overlay_script()]


def _pythonw_executable() -> str:
    exe = sys.executable
    candidate = os.path.join(os.path.dirname(exe), 'pythonw.exe')
    return candidate if os.path.exists(candidate) else exe


@app.route('/api/display-mode', methods=['POST'])
def set_display_mode_route():
    """保留旧版显示方式，按请求关闭桌面悬浮窗。"""
    data = request.json or {}
    mode = _normalize_display_mode(data.get('mode'))
    with _config_write_lock:
        config.DISPLAY_MODE = mode
        applied_ms = config.bump_config_applied_at_ms()
    closed = 0
    if mode == 'vr' and data.get('close_panels') is True:
        try:
            from panel_launcher import close_all_panels
            closed = close_all_panels()
        except Exception:
            pass
    return jsonify({'success': True, 'mode': mode, 'closed_panels': closed,
                    'config_applied_at_ms': applied_ms})


@app.route('/api/vr/overlay-enabled', methods=['GET', 'POST'])
def vr_overlay_enabled_route():
    if request.method == 'POST':
        if not _same_origin_request():
            return jsonify(success=False, message='forbidden'), 403
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or type(body.get('enabled')) is not bool:
            return jsonify(success=False, message='enabled must be a boolean'), 400
    should_launch = False
    with _config_write_lock:
        if request.method == 'POST':
            config.VR_OVERLAY_ENABLED = body['enabled']
            config.bump_config_applied_at_ms()
            should_launch = bool(body['enabled'])
        payload = {
            'success': True,
            'enabled': _vr_overlay_enabled(),
            'config_applied_at_ms': config.CONFIG_APPLIED_AT_MS,
        }
    if should_launch and not os.environ.get('PYTEST_CURRENT_TEST'):
        _ensure_vr_overlay_launched()
    return jsonify(payload)


@app.route('/api/vr/hello', methods=['POST'])
def vr_hello_route():
    """VR 附属程序每 2 秒报到一次，也能在 UDP 停止时拿到开关状态。"""
    import vr_bridge
    from vr_overlay.settings import read_overlay_reset_version

    vr_bridge.mark_overlay_seen(request.get_json(silent=True) or {})
    with _config_write_lock:
        return jsonify({
            'success': True,
            'display_mode': _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop')),
            'vr_overlay_enabled': _vr_overlay_enabled(),
            'config_applied_at_ms': config.CONFIG_APPLIED_AT_MS,
            'udp_port': int(getattr(config, 'VR_OVERLAY_UDP_PORT', 5012)),
            'overlay_reset_version': read_overlay_reset_version(),
        })


@app.route('/api/vr/status', methods=['GET'])
def vr_status_route():
    import vr_bridge
    status = vr_bridge.overlay_status()
    status['display_mode'] = _normalize_display_mode(getattr(config, 'DISPLAY_MODE', 'desktop'))
    status['vr_overlay_enabled'] = _vr_overlay_enabled()
    try:
        if getattr(sys, 'frozen', False):
            status['openvr_installed'] = os.path.exists(_vr_overlay_command()[0])
        else:
            import importlib.util
            status['openvr_installed'] = importlib.util.find_spec('openvr') is not None
    except Exception:
        status['openvr_installed'] = False
    return jsonify({'success': True, **status})


@app.route('/api/vr/launch', methods=['POST'])
def vr_launch_route():
    """手动启动 VR 附属程序（第一次用它把自己注册进 SteamVR，之后 SteamVR 会自动启动）。"""
    result = _ensure_vr_overlay_launched()
    return jsonify(result), (200 if result.get('success') else 500)


@app.get('/api/vr/lexicon/stats')
def vr_lexicon_stats_route():
    from vr_overlay.user_lexicon import UserLexiconStore

    return jsonify(UserLexiconStore().stats())


@app.post('/api/vr/lexicon/import')
def vr_lexicon_import_route():
    from werkzeug.exceptions import RequestEntityTooLarge
    from vr_overlay.user_lexicon import UserLexiconStore

    try:
        if request.is_json:
            payload = request.get_json(silent=True)
            if (not isinstance(payload, dict) or not isinstance(payload.get('text'), str)
                    or not isinstance(payload.get('filename', ''), str)):
                raise ValueError('Expected JSON with text and optional filename')
            data, filename = payload['text'].encode('utf-8'), payload.get('filename', '')
        else:
            file = request.files.get('file')
            if file is None:
                raise ValueError('Expected a dictionary file')
            data, filename = file.read(_VR_LEXICON_MAX_FILE_SIZE + 1), file.filename or ''
        if len(data) > _VR_LEXICON_MAX_FILE_SIZE:
            raise RequestEntityTooLarge()
        if not data:
            raise ValueError('The dictionary file is empty')
        result = UserLexiconStore().import_bytes(data, filename)
        return jsonify(success=True, **result)
    except RequestEntityTooLarge:
        return jsonify(success=False, message='Dictionary upload exceeds 32 MB'), 413
    except ValueError as error:
        return jsonify(success=False, message=str(error)), 400
    except OSError:
        return jsonify(success=False, message='Unable to save the VR keyboard dictionary'), 500


@app.post('/api/vr/lexicon/clear')
def vr_lexicon_clear_route():
    from vr_overlay.user_lexicon import UserLexiconStore

    try:
        payload = request.get_json(silent=True) if request.is_json else {}
        if not isinstance(payload, dict):
            raise ValueError('Expected a JSON object')
        return jsonify(success=True, **UserLexiconStore().clear(payload.get('source', 'all')))
    except ValueError as error:
        return jsonify(success=False, message=str(error)), 400
    except OSError:
        return jsonify(success=False, message='Unable to clear the VR keyboard dictionary'), 500


# ---------- 「词语设置」页 ----------

@app.route('/api/words/hot-words', methods=['GET', 'POST'])
def hot_words_route():
    """识别热词：GET 返回内置 + 自定义；POST {lang, words} 覆盖保存自定义的那份（下次启动模式时生效）。"""
    import word_settings
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        try:
            words = word_settings.save_hot_words(data.get('lang'), data.get('words'))
        except ValueError as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        except OSError as e:
            return jsonify({'success': False, 'message': f'保存失败: {e}'}), 500
        print(f"[词语设置] 已保存 {data.get('lang')} 自定义热词 {len(words)} 个")
        return jsonify({'success': True, 'words': words, **word_settings.get_hot_words()})
    return jsonify(word_settings.get_hot_words())


@app.route('/api/words/terms', methods=['GET', 'POST'])
def terms_route():
    """翻译术语：GET 返回各译文语言的内置 + 自定义；POST {lang, entries} 覆盖保存自定义的那份（立即生效）。"""
    import word_settings
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        try:
            entries = word_settings.save_terms(data.get('lang'), data.get('entries'))
        except ValueError as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        except OSError as e:
            return jsonify({'success': False, 'message': f'保存失败: {e}'}), 500
        try:
            from terminology_manager import get_terminology_manager
            get_terminology_manager().reload()
        except Exception as e:
            print(f'[词语设置] 刷新术语缓存失败: {e}')
        print(f"[词语设置] 已保存 {data.get('lang')} 自定义术语 {len(entries)} 条")
        return jsonify({'success': True, 'entries': entries})
    return jsonify(word_settings.get_terms())


# ---------- 「详情」页 ----------

@app.route('/api/app-info', methods=['GET'])
def app_info_route():
    import platform
    import word_settings
    frozen = bool(getattr(sys, 'frozen', False))
    folders = word_settings.folder_paths()
    return jsonify({
        'version': APP_VERSION,
        'build': 'installed' if frozen else 'dev',
        'program_dir': os.path.dirname(sys.executable) if frozen else folders['data'],
        'data_dir': folders['data'],
        'folders': folders,
        'python': platform.python_version(),
        'os': f'{platform.system()} {platform.release()} ({platform.version()})',
        'uninstaller': bool(_uninstaller_path()),
        'repo_url': GITHUB_REPO_URL,
        'releases_url': GITHUB_RELEASES_URL,
    })


def _uninstaller_path():
    """安装版 exe 旁边的 Uninstall.exe（安装程序写的）；开发版没有。"""
    if not getattr(sys, 'frozen', False):
        return None
    path = os.path.join(os.path.dirname(sys.executable), 'Uninstall.exe')
    return path if os.path.isfile(path) else None


@app.route('/api/uninstall', methods=['POST'])
def uninstall_route():
    """「软件信息」页的「卸载」：打开卸载程序。确认、要不要保留数据、关掉本程序都由卸载程序自己来。"""
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    path = _uninstaller_path()
    if not path:
        return jsonify({'success': False, 'message': '没有找到卸载程序'}), 404
    import subprocess
    import tempfile
    try:
        # 当前目录不放在安装目录里，不然卸载程序删不掉它
        subprocess.Popen([path], cwd=tempfile.gettempdir(), close_fds=True)
    except OSError as e:
        return jsonify({'success': False, 'message': str(e)}), 500
    print('[卸载] 已打开卸载程序')
    return jsonify({'success': True})


@app.route('/api/open-folder', methods=['POST'])
def open_folder_route():
    """在资源管理器里打开「详情」/「词语设置」页上列出的文件夹（只认固定的几个键）。"""
    import word_settings
    key = str((request.get_json(silent=True) or {}).get('key', ''))
    path = word_settings.folder_paths().get(key)
    if not path:
        return jsonify({'success': False, 'message': '未知的文件夹'}), 400
    try:
        os.makedirs(path, exist_ok=True)
        os.startfile(path)
    except OSError as e:
        return jsonify({'success': False, 'message': f'打开失败: {e}'}), 500
    return jsonify({'success': True, 'path': path})


# ---------- 日志导出 / 分析错误（1.1.2） ----------

def _vr_overlay_log_path() -> str:
    import word_settings
    return os.path.join(word_settings.folder_paths()['vr'], 'overlay.log')


def _status_for_log() -> dict:
    status = _snapshot_service_status()
    status['modes'] = _snapshot_mode_status()
    return status


@app.route('/api/logs/export', methods=['GET'])
def export_logs_route():
    """「软件信息」页的「导出日志」：版本、系统、模式状态 + 全部日志，Key 都换成 ***。"""
    import log_tools
    try:
        text = log_tools.export_text(
            APP_VERSION,
            status=_status_for_log(),
            vr_log_path=_vr_overlay_log_path(),
            api_mode=str(request.args.get('api_mode', '') or '')[:20],
        )
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)}), 500
    return jsonify({'success': True, 'filename': log_tools.export_filename(), 'text': text})


@app.route('/api/logs/analyze', methods=['POST'])
def analyze_logs_route():
    """「运行日志」的「分析错误」。

    没填 Key：只用规则找问题，直接给结果（mode=local）。填了：再把去掉 Key 的日志发给网页上填的翻译模型（mode=llm）。
    Key 和模型由网页带过来（Key 只在浏览器里），这里不存。
    """
    import log_tools
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    body = request.get_json(silent=True) or {}
    keys_filled = body.get('keys_filled') if isinstance(body.get('keys_filled'), dict) else {}
    needs = [n for n in (body.get('needs') or []) if n in ('asr', 'llm')] or ['asr', 'llm']
    lines = log_tools.log_lines()
    findings = log_tools.analyze_rules(lines, keys_filled={k: bool(v) for k, v in keys_filled.items()}, needs=needs)
    llm = body.get('llm') if isinstance(body.get('llm'), dict) else {}
    base_url = str(llm.get('base_url') or '').strip()
    api_key = str(llm.get('api_key') or '').strip()
    model = str(llm.get('model') or '').strip()
    result = {'success': True, 'findings': findings, 'line_count': len(lines), 'mode': 'local'}
    if not api_key or not base_url or not model:
        result['reason'] = 'no_key' if not api_key else 'no_model'
        return jsonify(result)
    extra_body = None
    raw_extra = str(llm.get('extra_body') or '').strip()
    if raw_extra:
        try:
            parsed = json.loads(raw_extra)
            extra_body = parsed if isinstance(parsed, dict) else None
        except ValueError:
            extra_body = None
    try:
        text = log_tools.analyze_with_llm(
            lines, findings, base_url=base_url, api_key=api_key, model=model,
            language=str(body.get('language') or 'zh-CN'), extra_body=extra_body,
        )
    except Exception as exc:
        result['llm_error'] = log_tools.redact(str(exc), [api_key])[:400]
        return jsonify(result)
    result.update({'mode': 'llm', 'analysis': text, 'model': model})
    return jsonify(result)


# ---------- 个性化（1.1.2） ----------

def _personalization_payload(settings: dict) -> dict:
    return {'success': True, 'settings': settings}


@app.route('/api/personalization', methods=['GET'])
def personalization_get_route():
    import personalization
    return jsonify(_personalization_payload(personalization.load()))


@app.route('/api/personalization', methods=['POST'])
def personalization_save_route():
    import personalization
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    try:
        settings = personalization.save(request.get_json(silent=True) or {})
    except OSError as e:
        return jsonify({'success': False, 'message': f'保存失败: {e}'}), 500
    return jsonify(_personalization_payload(settings))


@app.route('/api/personalization/hero-image', methods=['GET'])
def personalization_image_route():
    """首页图片；?original=1 是上传的原图（重新裁剪用）。网址带 rev，换图后浏览器会重新取。"""
    import personalization
    from flask import Response
    settings = personalization.load()
    if request.args.get('original'):
        path = personalization.original_path(settings)
    else:
        path = personalization.hero_path() if settings['image']['custom'] else None
    if not path or not os.path.isfile(path):
        return jsonify({'success': False, 'message': 'not found'}), 404
    # 整个读进内存再发：send_file 会一直开着文件，Windows 上紧接着换图会「拒绝访问」
    try:
        with open(path, 'rb') as fh:
            data = fh.read()
    except OSError:
        return jsonify({'success': False, 'message': 'not found'}), 404
    mimetype = personalization.image_mimetype(personalization.detect_image(data[:16]) or 'jpg')
    return Response(data, mimetype=mimetype, headers={'Cache-Control': 'no-cache'})


@app.route('/api/personalization/hero-image', methods=['POST'])
def personalization_upload_route():
    """multipart：image = 裁好的图（必须），original = 原图（重新裁剪时不传，沿用之前的原图）。"""
    import personalization
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    limit = personalization.MAX_IMAGE_BYTES
    if request.content_length and request.content_length > limit * 2 + 1024 * 1024:
        return jsonify({'success': False, 'message': '图片太大了（最大 15 MB）'}), 413
    image = request.files.get('image')
    if image is None:
        return jsonify({'success': False, 'message': '没有收到图片'}), 400
    original = request.files.get('original')
    try:
        settings = personalization.save_hero_image(
            image.read(limit + 1), original.read(limit + 1) if original is not None else None)
    except personalization.PersonalizationError as e:
        return jsonify({'success': False, 'message': str(e)}), 400
    except OSError as e:
        return jsonify({'success': False, 'message': f'保存失败: {e}'}), 500
    return jsonify(_personalization_payload(settings))


@app.route('/api/personalization/hero-image', methods=['DELETE'])
def personalization_remove_image_route():
    import personalization
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    return jsonify(_personalization_payload(personalization.remove_hero_image()))


@app.route('/api/personalization/export', methods=['GET'])
def personalization_export_route():
    import personalization
    return jsonify({'success': True, 'filename': personalization.export_filename(),
                    'data': personalization.export_data(APP_VERSION)})


@app.route('/api/personalization/import', methods=['POST'])
def personalization_import_route():
    import personalization
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    if request.content_length and request.content_length > personalization.MAX_IMAGE_BYTES * 3:
        return jsonify({'success': False, 'message': '文件太大了'}), 413
    try:
        settings = personalization.import_data(request.get_json(silent=True))
    except personalization.PersonalizationError as e:
        return jsonify({'success': False, 'message': str(e)}), 400
    except OSError as e:
        return jsonify({'success': False, 'message': f'保存失败: {e}'}), 500
    return jsonify(_personalization_payload(settings))


@app.route('/api/personalization/reset', methods=['POST'])
def personalization_reset_route():
    import personalization
    if not _same_origin_request():
        return jsonify({'success': False, 'message': 'forbidden'}), 403
    return jsonify(_personalization_payload(personalization.reset()))


# ---------- 插件 ----------

def _same_origin_request() -> bool:
    """改插件的接口只接受本页面发来的请求。

    CORS 是全开的，别的网站也能往 127.0.0.1:5001 POST 表单；插件能跑代码，
    不能让随便一个网页替用户装上或打开。浏览器跨站请求一定带 Origin。
    """
    from urllib.parse import urlsplit
    host = request.host.lower()
    # 也挡住 DNS 重绑定（别的域名解析到 127.0.0.1）：Host 只认本机地址
    if urlsplit('//' + host).hostname not in ('127.0.0.1', 'localhost'):
        return False
    origin = request.headers.get('Origin')
    if not origin:
        return True
    try:
        return urlsplit(origin).netloc.lower() == host
    except ValueError:
        return False


def _plugin_error(e, status: int = 400):
    return jsonify({'success': False, 'message': str(e)}), status


@app.route('/api/plugins', methods=['GET'])
def plugins_list_route():
    from plugin_manager import plugin_manager
    return jsonify({'success': True, **plugin_manager.list_plugins()})


@app.route('/api/plugins/refresh', methods=['POST'])
def plugins_refresh_route():
    from plugin_manager import plugin_manager
    if not _same_origin_request():
        return _plugin_error('拒绝来自其他网页的请求', 403)
    plugin_manager.refresh()
    return jsonify({'success': True, **plugin_manager.list_plugins()})


@app.route('/api/plugins/import', methods=['POST'])
def plugins_import_route():
    """导入插件包：multipart 的 file 字段是 .zip；overwrite=1 时替换已装的同一个插件。"""
    from plugin_manager import MAX_PACKAGE_BYTES, PluginError, PluginExistsError, plugin_manager
    if not _same_origin_request():
        return _plugin_error('拒绝来自其他网页的请求', 403)
    if request.content_length and request.content_length > MAX_PACKAGE_BYTES + 1024 * 1024:
        return _plugin_error(f'插件包太大（超过 {MAX_PACKAGE_BYTES // 1024 // 1024} MB）', 413)
    upload = request.files.get('file')
    if upload is None:
        return _plugin_error('没有收到插件包')
    data = upload.read(MAX_PACKAGE_BYTES + 1)
    overwrite = str(request.form.get('overwrite', '')).lower() in ('1', 'true', 'yes')
    try:
        info = plugin_manager.install(data, overwrite=overwrite)
    except PluginExistsError as e:
        return jsonify({'success': False, 'exists': True, 'message': str(e),
                        'existing': e.existing, 'incoming': e.incoming}), 409
    except PluginError as e:
        return _plugin_error(e)
    except OSError as e:
        return _plugin_error(f'保存失败: {e}', 500)
    return jsonify({'success': True, 'plugin': info})


@app.route('/api/plugins/<plugin_id>/enabled', methods=['POST'])
def plugins_enable_route(plugin_id):
    from plugin_manager import PluginError, plugin_manager
    if not _same_origin_request():
        return _plugin_error('拒绝来自其他网页的请求', 403)
    enabled = (request.get_json(silent=True) or {}).get('enabled')
    try:
        info = plugin_manager.set_enabled(plugin_id, bool(enabled))
    except PluginError as e:
        return _plugin_error(e, 404)
    except OSError as e:
        return _plugin_error(f'保存失败: {e}', 500)
    return jsonify({'success': True, 'plugin': info})


@app.route('/api/plugins/<plugin_id>/settings', methods=['POST'])
def plugins_settings_route(plugin_id):
    from plugin_manager import PluginError, plugin_manager
    if not _same_origin_request():
        return _plugin_error('拒绝来自其他网页的请求', 403)
    values = (request.get_json(silent=True) or {}).get('settings')
    try:
        info = plugin_manager.save_settings(plugin_id, values)
    except PluginError as e:
        return _plugin_error(e)
    except OSError as e:
        return _plugin_error(f'保存失败: {e}', 500)
    return jsonify({'success': True, 'plugin': info})


@app.route('/api/plugins/<plugin_id>', methods=['DELETE'])
def plugins_delete_route(plugin_id):
    from plugin_manager import PluginError, plugin_manager
    if not _same_origin_request():
        return _plugin_error('拒绝来自其他网页的请求', 403)
    try:
        plugin_manager.delete(plugin_id)
    except PluginError as e:
        return _plugin_error(e)
    return jsonify({'success': True})


@app.route('/api/plugins/<plugin_id>/icon', methods=['GET'])
def plugins_icon_route(plugin_id):
    from flask import Response
    from plugin_manager import PluginError, plugin_manager
    try:
        data, mime = plugin_manager.icon(plugin_id)
    except PluginError:
        data, mime = None, None
    if not data:
        return Response(status=404)
    return Response(data, mimetype=mime, headers={'Cache-Control': 'no-store',
                                                  'X-Content-Type-Options': 'nosniff'})


def _plugin_call_api(method: str, path: str, payload=None):
    """插件的 ctx.call_api：在程序里直接调自己的接口（Flask 测试客户端，不走网络、不用管端口）。"""
    with app.test_client() as client:
        kwargs = {'base_url': 'http://127.0.0.1:5001'}
        if payload is not None:
            kwargs['json'] = payload
        resp = client.open(path, method=method, **kwargs)
        try:
            data = resp.get_json(silent=True)
        except Exception:
            data = None
        return resp.status_code, (data if data is not None else {'text': resp.get_data(as_text=True)[:2000]})


def _plugin_llm_chat(messages, *, max_tokens: int = 300, temperature: float = 0.0, timeout: float = 30.0) -> str:
    """插件的 ctx.llm_chat：用翻译那套大模型（网页推过来的实际地址、模型、Key、额外参数）问一句。"""
    import requests
    from proxy_detector import refresh_system_proxy_env
    base_url = str(getattr(config, 'LLM_BASE_URL', '') or '').strip()
    model = str(getattr(config, 'LLM_MODEL', '') or '').strip()
    api_key = str(getattr(config, 'LLM_API_KEY', '') or getattr(config, 'OPENAI_API_KEY', '') or '').strip()
    if not (base_url and model and api_key):
        raise RuntimeError('翻译用的大模型还没配好（打开一次网页，让「API 配置」推到后台）')
    payload = {
        'model': model,
        'messages': messages,
        'temperature': temperature,
        'max_tokens': max_tokens,
    }
    raw_extra = str(getattr(config, 'OPENAI_COMPAT_EXTRA_BODY_JSON', '') or '').strip()
    if raw_extra:
        try:
            extra = json.loads(raw_extra)
            if isinstance(extra, dict):
                for key, value in extra.items():
                    payload.setdefault(key, value)
        except ValueError:
            pass
    refresh_system_proxy_env()
    resp = requests.post(
        base_url.rstrip('/') + '/chat/completions',
        headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        timeout=timeout,
    )
    if resp.status_code >= 400:
        from log_tools import redact
        raise RuntimeError(f'HTTP {resp.status_code}: ' + redact((resp.text or '')[:300], [api_key]))
    try:
        content = resp.json()['choices'][0]['message']['content']
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError('模型没有返回内容')
    if isinstance(content, list):
        content = ''.join(str(part.get('text') or '') for part in content if isinstance(part, dict))
    from openai_compat_client import OpenAICompatClientBase
    return OpenAICompatClientBase.clean_response(str(content or ''))


def _load_plugins() -> None:
    try:
        import plugin_manager
        plugin_manager.APP_VERSION = APP_VERSION
        plugin_manager.set_host(call_api=_plugin_call_api, llm_chat=_plugin_llm_chat)
        plugin_manager.plugin_manager.load_all()
    except Exception as e:
        print(f'[插件] 加载插件失败: {e}')


_load_plugins()


def _ensure_vr_bridge() -> None:
    try:
        import vr_bridge
        vr_bridge.start_bridge(_vr_payload)
    except Exception as e:
        print(f'[VR] 推送线程启动失败: {e}')


def shutdown_ui_runtime():
    global _shutting_down
    with _service_control_lock:
        _shutting_down = True
    _, thread = _request_service_stop()
    if thread is not None and thread is not threading.current_thread():
        thread.join()
    _input_devices_probe.close()
    _vrchat_mic_probe.close()
    from vr_bridge import stop_bridge
    from vrchat_detector import close_detector
    stop_bridge()
    close_detector()
    from osc_manager import osc_manager
    asyncio.run(osc_manager.stop_server())


def control_port_in_use(port: int = 5001) -> bool:
    """5001 上已经有服务在听（另一个甘岚翻译）。

    Windows 上 Werkzeug 会设 SO_REUSEADDR，两个进程能同时绑同一端口，请求随机落到其中一个，
    两边都会开自我模式抢麦克风、一起往聊天框发，所以启动前要自己查一下。
    """
    import socket
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=0.5):
            return True
    except OSError:
        return False


if __name__ == '__main__':
    if control_port_in_use(5001):
        print('端口 5001 已被占用：已经有一个甘岚翻译在运行（开发版或安装版），本次不启动。')
        sys.exit(1)
    print('='*60)
    print('VRChat 翻译器 Web UI')
    print('访问 http://localhost:5001 打开控制面板')
    print('按 Ctrl+C 退出')
    print('='*60)
    _ensure_vr_bridge()
    try:
        app.run(host='127.0.0.1', port=5001, debug=False)
    finally:
        shutdown_ui_runtime()
