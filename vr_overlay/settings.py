"""VR 附属程序自己的设置（手腕显示什么、位置、大小）。存在 vr_overlay/settings.json。

翻译相关的设置（模式启停、译文语言、桌面/VR）归主程序管，通过 HTTP 改，不存在这里。
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading

from resource_path import get_writable_user_file

SETTINGS_PATH = get_writable_user_file('vr_overlay/settings.json')

MOUNTS = ('left_wrist', 'right_wrist', 'space')

UI_LANGUAGE_CODES = ('zh-CN', 'en', 'ja', 'ko')

DEFAULTS = {
    'ui_language': '',        # 附属程序界面语言；空 = 跟主程序（默认系统语言）
    'mount': 'left_wrist',
    'overlay_visible': True,
    'overlay_view': 'subtitles',
    'header_toggles_locked': False,
    'space_width': 0.56,      # 米
    'space_x': 0.0,
    'space_y': 0.0,
    'space_z': 0.0,           # 正值拉近
    'space_pitch': 0.0,
    'space_yaw': 0.0,
    'space_roll': 0.0,
    'space_locked': False,
    'space_follow_head_y': False,
    'ray_pitch_offset': -18.0,
    'wrist_width': 0.12,      # 米
    'wrist_offset_x': 0.0,   # 卡片自身的右方（米）
    'wrist_offset_y': 0.0,   # 卡片自身的上方（米）
    'wrist_offset_z': 0.0,   # 卡片朝向阅读者的法线（米）
    'wrist_along': 0.12,      # 沿手臂往手肘方向离手柄原点多远（米）
    'wrist_out': 0.045,       # 往手背方向偏多少（米）
    'wrist_up': -0.01,        # 上下（米）
    'wrist_roll': 0.0,        # 绕手臂再转多少度（连位置一起绕手臂转）
    'wrist_pitch': 0.0,       # 卡片绕自己的横轴转：正 = 上边往眼睛这边倾
    'wrist_yaw': 0.0,         # 卡片绕自己的竖轴转（左右倾斜）
    'wrist_spin': 0.0,        # 卡片在自己的平面里转
    'wrist_alpha': 0.95,
    'panel_bg_alpha': 0.85,
    'keyboard_width': 0.68,
    'keyboard_locked': False,
    'keyboard_poke_enabled': True,
    'keyboard_lang': 'zh',
    'keyboard_pinyin_correction': True,
    'wrist_font_scale': 1.0,  # 手腕卡片正文字号倍数
    'gaze_only': True,        # 抬腕看向手表时才显示
    'texture_upload': 'auto',  # auto = D3D11 贴图（不闪），失败自动退回；raw = 强制用 SetOverlayRaw（会闪，仅排查用）
    'spatial_enabled': True,
    'spatial_width': 0.65,
    'spatial_height': 0.36,
    'spatial_distance': 1.20,
    'spatial_offset_x': 0.0,
    'spatial_offset_y': 0.0,
    'spatial_alpha': 0.86,
    'spatial_font_scale': 1.0,
    'spatial_head_enter': 0.26,
    'spatial_head_exit': 0.34,
    'spatial_head_min_x': 0.08,
    'spatial_head_max_y': 0.16,
    'spatial_head_max_z': 0.18,
    'spatial_head_dwell': 0.20,
    'spatial_trigger_hold': 2.0,
    'spatial_trigger_tap': 0.80,
}

LIMITS = {
    'ray_pitch_offset': (-60.0, 30.0),
    'space_width': (0.25, 1.40),
    'space_x': (-1.20, 1.20),
    'space_y': (-0.80, 0.80),
    'space_z': (-1.50, 0.70),
    'wrist_width': (0.06, 0.40),
    'wrist_offset_x': (-0.25, 0.25),
    'wrist_offset_y': (-0.25, 0.25),
    'wrist_offset_z': (-0.25, 0.35),
    'wrist_along': (-0.20, 0.40),
    'wrist_out': (-0.15, 0.25),
    'wrist_up': (-0.20, 0.20),
    'wrist_alpha': (0.3, 1.0),
    'panel_bg_alpha': (0.0, 1.0),
    'keyboard_width': (0.30, 1.20),
    'wrist_font_scale': (0.7, 1.6),
    'spatial_width': (0.20, 1.60),
    'spatial_height': (0.12, 1.10),
    'spatial_distance': (0.50, 3.50),
    'spatial_offset_x': (-0.55, 0.55),
    'spatial_offset_y': (-0.45, 0.45),
    'spatial_alpha': (0.15, 1.0),
    'spatial_font_scale': (0.6, 1.8),
    'spatial_head_enter': (0.15, 0.30),
    'spatial_head_exit': (0.31, 0.45),
    'spatial_head_min_x': (0.04, 0.12),
    'spatial_head_max_y': (0.08, 0.24),
    'spatial_head_max_z': (0.10, 0.25),
    'spatial_head_dwell': (0.10, 0.50),
    'spatial_trigger_hold': (1.0, 5.0),
    'spatial_trigger_tap': (0.25, 1.0),
}

# 角度不设上下限，超过 180° 接着转到 -180°（可以转一整圈）
WRIST_ANGLE_KEYS = ('wrist_roll', 'wrist_pitch', 'wrist_yaw', 'wrist_spin')
SPACE_ANGLE_KEYS = ('space_pitch', 'space_yaw', 'space_roll')
ANGLE_KEYS = WRIST_ANGLE_KEYS + SPACE_ANGLE_KEYS
POSE_KEYS = ('wrist_width', 'wrist_along', 'wrist_out', 'wrist_up',
             'wrist_offset_x', 'wrist_offset_y', 'wrist_offset_z') + WRIST_ANGLE_KEYS
SPACE_POSE_KEYS = ('space_width', 'space_x', 'space_y', 'space_z') + SPACE_ANGLE_KEYS
OVERLAY_RESET_VERSION = 'overlay_reset_version'
APPLIED_RESET_VERSION = 'applied_reset_version'
OVERLAY_RESET_VALUES = {
    **{key: DEFAULTS[key] for key in POSE_KEYS + SPACE_POSE_KEYS},
    'mount': 'space',
    'space_locked': False,
    'space_follow_head_y': False,
    'overlay_visible': True,
}


def reset_version(value):
    return value if type(value) is int and value > 0 else 0


@contextmanager
def _settings_lock(path):
    # The sidecar stays in place when the JSON is replaced.
    with path.with_suffix(path.suffix + '.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield


def _read_json(path):
    try:
        with path.open(encoding='utf-8') as file:
            raw = json.load(file)
    except FileNotFoundError:
        return {}
    if not isinstance(raw, dict):
        raise ValueError('VR settings must be a JSON object')
    return raw


def _replace_json(path, data):
    staging = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                 prefix=path.name + '.', suffix='.tmp', delete=False)
    temporary = Path(staging.name)
    try:
        with staging as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path):
    if path is None or not path.exists():
        return {}
    with _settings_lock(path):
        return _read_json(path)


def read_overlay_reset_version():
    try:
        return reset_version(_load_json(Path(SETTINGS_PATH)).get(OVERLAY_RESET_VERSION))
    except (OSError, ValueError):
        return 0


class Settings:
    def __init__(self, path: str | Path | None = SETTINGS_PATH):
        self.path = Path(path).resolve() if path is not None else None
        self._lock = threading.RLock()
        self.data = dict(DEFAULTS)
        self.overlay_reset_version = 0
        self.applied_reset_version = 0
        self.version = 0
        self.load()

    def load(self) -> None:
        if self.path is None:
            return
        with self._lock:
            try:
                self._update_from_raw(_load_json(self.path))
            except (OSError, ValueError):
                pass

    def _update_from_raw(self, raw):
        data = dict(DEFAULTS)
        if 'left_wrist' in raw or 'right_wrist' in raw:
            sides = [side for side, default in zip(MOUNTS[:2], ('others', 'self'))
                     if raw.get(side, default) in ('others', 'self', 'screen')]
            if sides:
                data['mount'] = sides[0]
            data['overlay_visible'] = bool(sides)
        data.update({key: self._clean(key, raw[key], default)
                     for key, default in DEFAULTS.items() if key in raw})
        generation = reset_version(raw.get(OVERLAY_RESET_VERSION))
        if self.data != data or self.overlay_reset_version != generation:
            self.version += 1
        self.data = data
        self.overlay_reset_version = generation
        self.applied_reset_version = min(generation, reset_version(raw.get(APPLIED_RESET_VERSION)))

    def _commit(self, changes, *, expected_reset_version=None):
        with self._lock:
            path = self.path
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
            with _settings_lock(path) if path is not None else nullcontext():
                raw = _read_json(path) if path is not None else {
                    **self.data, OVERLAY_RESET_VERSION: self.overlay_reset_version,
                    APPLIED_RESET_VERSION: self.applied_reset_version,
                }
                self._update_from_raw(raw)
                if expected_reset_version is not None and self.overlay_reset_version != expected_reset_version:
                    return False
                updated = dict(raw, **changes(self))
                if path is not None and updated != raw:
                    _replace_json(path, updated)
                self._update_from_raw(updated)
                return True

    def reset_overlay_position(self) -> int:
        """Commit the reset, raising on a storage failure so the caller can report it."""
        with self._lock:
            self._commit(lambda settings: {
                **OVERLAY_RESET_VALUES, OVERLAY_RESET_VERSION: settings.overlay_reset_version + 1,
            })
            return self.overlay_reset_version

    def mark_reset_applied(self, version) -> bool:
        try:
            return self._commit(lambda _: {APPLIED_RESET_VERSION: version}, expected_reset_version=version)
        except (OSError, ValueError):
            return False

    @staticmethod
    def _clean(key, value, default):
        if key == 'mount':
            return value if value in MOUNTS else default
        if key == 'overlay_view':
            return default
        if key == 'ui_language':
            return value if value in UI_LANGUAGE_CODES or value == '' else default
        if key == 'texture_upload':
            return value if value in ('auto', 'raw') else default
        if key == 'keyboard_lang':
            return value if value in ('en', 'zh', 'ja') else default
        if key in ('spatial_enabled', 'overlay_visible', 'space_locked', 'space_follow_head_y',
                   'header_toggles_locked', 'keyboard_locked', 'keyboard_poke_enabled', 'keyboard_pinyin_correction'):
            return value if isinstance(value, bool) else default
        if isinstance(default, bool):
            return bool(value)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(number):
            return default
        if key in ANGLE_KEYS:
            return round((number + 180.0) % 360.0 - 180.0, 4)
        low, high = LIMITS.get(key, (number, number))
        return round(min(high, max(low, number)), 4)

    def get(self, key):
        return self.data.get(key, DEFAULTS.get(key))

    def set(self, key, value) -> None:
        self.set_many({key: value})

    def set_many(self, changes, *, expected_reset_version=None) -> bool:
        def clean(settings):
            return {key: settings._clean(key, value, DEFAULTS[key]) for key, value in changes.items()
                    if settings.get(key) != value}

        return self._save_changes(clean, expected_reset_version=expected_reset_version)

    def _save_changes(self, changes, *, expected_reset_version=None):
        try:
            return self._commit(changes, expected_reset_version=expected_reset_version)
        except (OSError, ValueError) as exc:
            print(f'[VR] 保存设置失败: {exc}')
            return False

    def adjust(self, key, delta) -> None:
        self._save_changes(lambda settings: {
            key: settings._clean(key, float(settings.get(key)) + float(delta), DEFAULTS[key]),
        })

    def reset_wrist_pose(self) -> None:
        self.set_many({key: DEFAULTS[key] for key in POSE_KEYS})

    def reset_space_pose(self) -> None:
        self.set_many({key: DEFAULTS[key] for key in SPACE_POSE_KEYS})

    def reset_spatial_offset(self) -> None:
        self.set_many({'spatial_offset_x': 0.0, 'spatial_offset_y': 0.0})
