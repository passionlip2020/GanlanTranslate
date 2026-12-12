"""甘岚翻译 VR 附属程序（SteamVR overlay）。

- 第一次运行时把自己注册进 SteamVR 并开启自动启动，之后 SteamVR 一启动就会拉起它。
- 统一悬浮窗显示他人和自我字幕，可挂在任一手腕或固定在空间。它自行处理手柄射线。
- 设置在统一悬浮窗内；字幕由主程序通过 UDP 推送，设置操作走 HTTP 接口。

运行：.venv\\Scripts\\pythonw.exe vr_overlay\\main.py [--manual]
  --manual：手动启动。SteamVR 没开时等它开，不会自己去拉起 SteamVR。
安装版是 GanlanTranslateVR.exe（入口 run_vr.py），设置、日志、manifest 放在 exe 旁边的 vr_overlay 文件夹。
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import os
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

FROZEN = getattr(sys, 'frozen', False)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
if FROZEN:
    # 打包版：_internal 里不放可写文件，放到 exe 旁边
    DATA_DIR = os.path.join(os.path.dirname(sys.executable), 'vr_overlay')
else:
    DATA_DIR = HERE
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    os.chdir(ROOT)

import numpy as np  # noqa: E402
import openvr  # noqa: E402

from vr_overlay import d3d_texture, render  # noqa: E402
from vr_overlay.keyboard_overlay import KeyboardOverlay  # noqa: E402
from vr_overlay.link import AlreadyRunning, MainLink, spatial_ocr_provider  # noqa: E402
from vr_overlay.settings import OVERLAY_RESET_VERSION, Settings  # noqa: E402
from vr_overlay.spatial_capture import SpatialCapture  # noqa: E402
from vr_overlay.spatial_input import MANIFEST as ACTION_MANIFEST, InputFrame, SteamVRInput, tracked_frame  # noqa: E402
from vr_overlay.spatial_overlay import SpatialOverlayController, arbitrate_world  # noqa: E402
from vr_overlay.unified_overlay import UnifiedOverlay, axis_rotation  # noqa: E402

APP_KEY = 'ganlan.vroverlay'
MANIFEST_PATH = os.path.join(DATA_DIR, 'ganlan_vr.vrmanifest')
ICON_PATH = os.path.join(HERE, 'icon.png')
LOG_PATH = os.path.join(DATA_DIR, 'overlay.log')
FRAME_INTERVAL = 1 / 60
OTHERS_HISTORY_MAX = 40      # 附属程序自己攒的他人历史条数（主程序每次只推最近几条）
SELF_HISTORY_MAX = 30

log = logging.getLogger('vr_overlay')


# ---------------- 工具 ----------------

def setup_logging() -> None:
    handler = logging.FileHandler(LOG_PATH, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    if sys.stdout is not None:
        logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

    def _excepthook(exc_type, exc, tb):
        log.error('未处理的异常', exc_info=(exc_type, exc, tb))
    sys.excepthook = _excepthook


def steamvr_running() -> bool:
    try:
        out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq vrserver.exe', '/NH'],
                             capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
        return 'vrserver.exe' in out.lower()
    except Exception:
        return False


def pythonw_path() -> str:
    exe = sys.executable
    candidate = os.path.join(os.path.dirname(exe), 'pythonw.exe')
    return candidate if os.path.exists(candidate) else exe


def write_manifest() -> None:
    manifest = {
        'source': 'builtin',
        'applications': [{
            'app_key': APP_KEY,
            'launch_type': 'binary',
            'binary_path_windows': sys.executable if FROZEN else pythonw_path(),
            'arguments': '' if FROZEN else f'"{os.path.abspath(__file__)}"',
            # SteamVR uses this manifest flag for startup overlay apps.
            'is_dashboard_overlay': True,
            'action_manifest_path': str(ACTION_MANIFEST),
            'image_path': ICON_PATH,
            'strings': {
                'en_us': {'name': 'Ganlan Translate VR', 'description': 'Wrist subtitles and settings for Ganlan Translate'},
                'zh_cn': {'name': '甘岚翻译 VR', 'description': '手腕字幕和设置面板'},
            },
        }],
    }
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def forget_moved_install(apps) -> None:
    """装到了新位置（正式版起安装目录从测试版的 GanLan 改成 Ganlan Translate）时，SteamVR 里还登记着旧目录的
    manifest，同一个 app key 两份会冲突。登记的程序路径和自己不一样时，按旧路径推出旧 manifest 的位置注销掉。"""
    if not FROZEN:
        return
    try:
        if not apps.isApplicationInstalled(APP_KEY):
            return
        old_binary = apps.getApplicationPropertyString(APP_KEY, openvr.VRApplicationProperty_BinaryPath_String)
    except Exception:
        return
    if not old_binary or os.path.normcase(os.path.abspath(old_binary)) == os.path.normcase(sys.executable):
        return
    old_manifest = os.path.join(os.path.dirname(old_binary), 'vr_overlay', os.path.basename(MANIFEST_PATH))
    try:
        apps.removeApplicationManifest(old_manifest)
        log.info('已从 SteamVR 注销旧位置的 manifest：%s', old_manifest)
    except Exception as exc:
        log.warning('注销旧位置的 manifest 失败（%s）: %r', old_manifest, exc)


def register_with_steamvr() -> None:
    """注册 manifest 并开启「SteamVR 启动时自动启动」。每次启动都做一遍，路径变了也能更新。"""
    write_manifest()
    apps = openvr.VRApplications()
    forget_moved_install(apps)
    try:
        apps.addApplicationManifest(MANIFEST_PATH, False)
    except Exception as exc:
        log.warning('注册 manifest 失败: %s', exc)
        return
    try:
        apps.setApplicationAutoLaunch(APP_KEY, True)
        log.info('已注册到 SteamVR，自动启动：%s', apps.getApplicationAutoLaunch(APP_KEY))
    except Exception as exc:
        log.warning('设置自动启动失败: %s', exc)
    try:
        apps.identifyApplication(os.getpid(), APP_KEY)
    except Exception:
        pass


def wrist_transform(side: str, s: Settings) -> np.ndarray:
    """手柄坐标系里手表的位置。

    手柄坐标：+X 右，+Y 上，-Z 朝前（指向手指方向），+Z 朝手腕。
    正常握持时左手背朝 -X，右手背朝 +X。卡片法线朝手背，文字的「右」：
    左手指向手指（-Z），右手指向手肘（+Z）——这样手心朝下抬腕看时，文字正着读。

    角度（姿态与语言设置）：
    - wrist_roll：绕手臂（手柄 Z 轴）转，位置也跟着绕手臂转。
    - wrist_pitch / wrist_yaw / wrist_spin：卡片绕自己的横轴 / 竖轴 / 法线转，位置不动。
    两只手用同一组数，左手的 roll / yaw / spin 取反，效果左右镜像对称（pitch 本来就对称）。
    wrist_offset_x/y/z 使用旋转后的卡片坐标，两只手都是向阅读者的右方 / 上方 / 眼睛移动。
    """
    sign = -1.0 if side == 'left' else 1.0
    normal = np.array([sign, 0.0, 0.0])
    right = np.array([0.0, 0.0, -1.0 if side == 'left' else 1.0])
    up = np.cross(normal, right)
    rot = np.column_stack([right, up, normal])
    rz = axis_rotation('z', s.get('wrist_roll') * -sign)
    # 卡片自己的坐标：x 右、y 上、z 法线（朝眼睛）
    local = (axis_rotation('y', s.get('wrist_yaw') * -sign)
             @ axis_rotation('x', s.get('wrist_pitch'))
             @ axis_rotation('z', s.get('wrist_spin') * -sign))
    rot = rz @ rot @ local
    pos = np.array([sign * float(s.get('wrist_out')), float(s.get('wrist_up')), float(s.get('wrist_along'))])
    offset = np.array([s.get(key) for key in ('wrist_offset_x', 'wrist_offset_y', 'wrist_offset_z')])
    pos = rz @ pos + rot @ offset
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = pos
    return m


# ---------------- 主体 ----------------

class OverlayApp:
    def __init__(self, link: MainLink, settings: Settings):
        self.link = link
        self.settings = settings
        self.overlay = openvr.VROverlay()
        self.system = openvr.VRSystem()
        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        self._uploaded = {}          # overlay -> 上次成功交给 SteamVR 的画面摘要
        self._upload_retry_at = {}   # overlay -> 失败后什么时候再试
        self._last_upload_warn = 0.0
        self._last_loop_error = 0.0
        self.others_history = []          # 他人历史（按 ts 合并主程序推来的最近几条）
        self.self_history: list[dict] = []
        self._history_version = -1
        self._vr_textures = {}       # overlay -> openvr.Texture_t（指向 self._d3d 里的贴图）
        self._d3d = self._init_d3d()
        self.unified = UnifiedOverlay(
            settings, self.overlay, self._upload, wrist_transform, self.on_action,
            prefix=APP_KEY, hover_texture=lambda: self._d3d is not None,
        )
        self.keyboard = KeyboardOverlay(
            settings, self.overlay, self._upload, self.link, prefix=APP_KEY,
            pulse=self._pulse, hover_texture=lambda: self._d3d is not None,
        )
        self.inputs = None
        self.spatial = None
        try:
            self.inputs = SteamVRInput(self.system, openvr.VRInput())
            self.spatial = SpatialOverlayController(
                settings, self.inputs, SpatialCapture(self.system, openvr.VRCompositor()), self.overlay,
                link.spatial_translate, key_prefix=f'{APP_KEY}.spatial', upload=self._upload,
            )
        except openvr.OpenVRError:
            log.exception('空间截图翻译初始化失败')

    def _pulse(self, side, double=False, light=False):
        if self.inputs:
            self.inputs.pulse(side, double=double, light=light)

    def _init_d3d(self):
        """建 D3D11 贴图（见 d3d_texture），失败就退回 SetOverlayRaw。"""
        if self.settings.get('texture_upload') == 'raw':
            log.info('贴图方式：SetOverlayRaw（settings.json 里 texture_upload=raw）')
            return None
        try:
            adapter = self.system.getDXGIOutputInfo()
            d3d = d3d_texture.D3D11Textures(adapter)
        except Exception as exc:
            log.warning('D3D11 初始化失败，改用 SetOverlayRaw（换图时可能会闪）: %r', exc)
            return None
        log.info('贴图方式：D3D11，显卡 %s（%s）', adapter, d3d.adapter_name)
        return d3d

    # ---------- 贴图 ----------

    def _upload(self, handle, img) -> bool:
        """把画面交给 SteamVR，返回 True 表示 SteamVR 那边已经是这张。

        优先用 D3D11 贴图 + SetOverlayTexture（d3d_texture.py）。退回 SetOverlayRaw 时要注意：
        - 它每次都让 SteamVR 新建一张贴图，换图时会空一帧。
        - 每次都占一块共享内存，SteamVR 取走才释放，最多 200 块（真机日志：「Refusing to create memory
          block because 201 blocks are already outstanding」）。所以内容没变就不传；隐藏的手腕卡片不传
          （SteamVR 不取，内存块一直占着）。
        - 失败了保留上一张、过一秒再试。不再退回 SetOverlayFromFile：它是异步加载，每次都空一帧（一直闪），
          写同一个 PNG 还会撞上 SteamVR 正在读而 PermissionError 崩溃。
        """
        data = img.tobytes()
        digest = hashlib.blake2b(data, digest_size=16).digest()
        if self._uploaded.get(handle) == digest:
            return True
        now = time.time()
        if now < self._upload_retry_at.get(handle, 0.0):
            return False
        if self._d3d is not None:
            try:
                tex = self._vr_textures.get(handle)
                if tex is None:
                    tex = openvr.Texture_t()
                    tex.eType = openvr.TextureType_DirectX
                    tex.eColorSpace = openvr.ColorSpace_Auto
                    self._vr_textures[handle] = tex
                tex.handle = self._d3d.update(handle, data, img.width, img.height)
                self.overlay.setOverlayTexture(handle, tex)
                # SteamVR 在 SetOverlayTexture 里把拷贝命令排进我们的上下文，不提交就一直是空贴图（见 d3d_texture.flush）
                self._d3d.flush()
            except Exception as exc:
                log.warning('D3D11 贴图失败，改用 SetOverlayRaw（换图时可能会闪）: %r', exc)
                self._close_d3d()
                # 其他 overlay 也要用 Raw 重画重传
                self._uploaded.clear()
                surfaces = [self.unified.content, self.unified.cursor]
                keyboard = getattr(self, 'keyboard', None)
                if keyboard is not None:
                    surfaces += [keyboard.surface, *keyboard.cursors.values()]
                if self.spatial is not None:
                    surfaces.extend(self.spatial.surfaces)
                for surface in surfaces:
                    surface.invalidate_texture()
            else:
                self._uploaded[handle] = digest
                return True
        buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        try:
            self.overlay.setOverlayRaw(handle, buf, img.width, img.height, 4)
        except Exception as exc:
            self._upload_retry_at[handle] = now + 1.0
            self._uploaded.pop(handle, None)
            if now - self._last_upload_warn > 10:
                self._last_upload_warn = now
                log.warning('setOverlayRaw 失败（%dx%d），保留上一张画面，1 秒后再试: %r',
                            img.width, img.height, exc)
            return False
        self._uploaded[handle] = digest
        return True

    def _close_d3d(self) -> None:
        d3d, self._d3d = self._d3d, None
        self._vr_textures.clear()
        if d3d is not None:
            try:
                d3d.close()
            except Exception:
                pass

    def _link_state(self) -> dict:
        return {
            'connected': self.link.connected,
            'busy': set(self.link.busy),
            'toast': self.link.current_toast(),
        }

    def ui_language(self, payload: dict) -> str:
        """VR 设置里选过就用选的；没选过跟主程序的界面语言，主程序没连上就用系统语言。"""
        chosen = self.settings.get('ui_language')
        if chosen:
            return chosen
        if payload.get('ui_language'):
            return payload['ui_language']
        import ui_locale
        return ui_locale.system_ui_language()

    def update_history(self) -> None:
        """Cache recent Others and finalized Self subtitles for paging."""
        if self._history_version == self.link.version:
            return
        self._history_version = self.link.version
        snapshot = self.link.snapshot()
        own = snapshot.get('self') or {}
        entry = {field: own.get(field) or '' for field in render.SELF_TRANSLATION_FIELDS}
        if not own.get('ongoing') and any(entry.values()) and (
                not self.self_history or entry != self.self_history[0]):
            self.self_history.insert(0, entry)
            del self.self_history[SELF_HISTORY_MAX:]
            self.unified.pages['self'] = 0
        lines = (snapshot.get('others') or {}).get('lines') or []
        if not lines:
            return
        if any(not line.get('ts') for line in lines):
            return   # 旧版主程序不带 ts，就只用它推来的几条
        index = {line.get('ts'): i for i, line in enumerate(self.others_history)}
        for line in lines:
            i = index.get(line.get('ts'))
            if i is None:
                self.others_history.append(dict(line))
            else:
                self.others_history[i] = dict(line)
        self.others_history.sort(key=lambda line: line.get('ts') or 0)
        del self.others_history[:-OTHERS_HISTORY_MAX]

    def _spatial_ocr_provider(self, payload):
        provider = spatial_ocr_provider(payload) or getattr(self.link, 'last_spatial_ocr_provider', None)
        return provider if provider in ('local', 'cloud') else 'cloud'

    def _subtitle_payload(self, payload: dict) -> dict:
        payload = dict(payload)
        payload['self'] = dict(payload.get('self') or {}, history=list(self.self_history))
        if self.others_history and isinstance(payload.get('others'), dict):
            payload['others'] = dict(payload['others'], lines=list(self.others_history))
        return payload

    # ---------- 事件 ----------

    def poll_events(self) -> bool:
        """返回 False 表示 SteamVR 要我们退出。"""
        event = openvr.VREvent_t()
        while self.system.pollNextEvent(event):
            if event.eventType == openvr.VREvent_Quit:
                log.info('SteamVR 要求退出')
                try:
                    self.system.acknowledgeQuit_Exiting()
                except Exception:
                    pass
                return False
        return True

    def on_action(self, action) -> None:
        kind = action[0]
        link, unified = self.link, self.unified
        if kind == 'menu':
            unified.settings_menu = None if unified.settings_menu == action[1] else action[1]
            return
        unified.settings_menu = None
        if kind == 'settings_toggle':
            unified.settings_open = not unified.settings_open
        elif kind == 'close_menu':
            return
        elif kind == 'settings_tab' and action[1] in render.SETTINGS_TABS:
            unified.settings_tab = action[1]
        elif kind == 'toggle_lane':
            lane = action[1]
            enabled = not render.lane_enabled(link.snapshot(), self.settings.data, lane)
            if lane == 'screenshot':
                if self.spatial is None:
                    self.settings.set('spatial_enabled', enabled)
                else:
                    self.spatial.set_enabled(enabled)
            link.set_toggles(**{lane: enabled})
        elif kind == 'toggle_vrc_mic_sync':
            link.set_sync_vrc_mic(not link.snapshot().get('sync_vrc_mic_state', False))
        elif kind == 'lang':
            link.set_language(action[1], action[2])
        elif kind == 'adjust_group':
            last = len(render.adjust_groups(self.settings.get('mount'))) - 1
            unified.adjust_group = max(0, min(last, unified.adjust_group + action[1]))
        elif kind == 'ui_lang':
            self.settings.set('ui_language', action[1])
        elif kind == 'mount':
            self.settings.set('mount', action[1])
            unified.adjust_group = 0
        elif kind == 'panel_collapsed':
            if not action[1] and not self.settings.get('overlay_visible'):
                self.settings.set('overlay_visible', True)
            unified.set_collapsed(action[1])
        elif kind == 'reset_pose':
            if self.settings.get('mount') == 'space':
                self.settings.reset_space_pose()
            else:
                self.settings.reset_wrist_pose()
            unified.reset_space()
        elif kind == 'reset_spatial_offset':
            self.settings.reset_spatial_offset()
            if self.spatial is not None:
                self.spatial._offset = None
        elif kind == 'lock' and self.settings.get('mount') == 'space':
            locked = not self.settings.get('space_locked')
            self.settings.set('space_locked', locked)
            if locked:
                self.unified.cancel()
        elif kind == 'panel_page':
            self.unified.pages[action[1]] = action[2]
        elif kind == 'confirm_mode':
            link.self_confirm_mode(action[1])
        elif kind == 'reverse_mode':
            link.reverse_translation_mode(action[1])
        elif kind == 'dictation_toggle':
            link.self_dictation('toggle')
        elif kind == 'pending':
            link.self_confirm_action(*action[1:])
        elif kind in ('keyboard_toggle', 'keyboard_reset'):
            keyboard = getattr(self, 'keyboard', None)
            if keyboard is not None:
                (keyboard.toggle if kind == 'keyboard_toggle' else keyboard.reset_pose)()
        elif kind == 'toggle':
            key = action[1]
            value = not self.settings.get(key)
            if key == 'overlay_visible':
                self.settings.set(key, value)
                unified.settings_open = False
                unified.set_collapsed(not value)
            else:
                self.settings.set(key, value)
        elif kind == 'adjust':
            self.settings.adjust(action[1], action[2])
        elif kind == 'spatial_ocr_provider':
            link.set_spatial_ocr_provider(action[1])

    def _set_overlay_visibility(self, visible, version, **settings):
        if not self.settings.set_many(dict(settings, overlay_visible=visible), expected_reset_version=version):
            return
        self.unified.settings_open = False
        self.unified.settings_menu = None
        self.unified.set_collapsed(False)
        if not visible:
            self.unified.hide_and_cancel()

    def apply_link_commands(self) -> None:
        """主程序推来的命令（语音控制插件「左手显示字幕」之类），与悬浮窗共用可见性设置。"""
        wrist_commands = getattr(self, '_wrist_commands', [])
        requested = getattr(self, '_requested_reset_version', 0)
        for command in self.link.pop_commands():
            if command.get('kind') == 'reset_overlay_position':
                requested = command[OVERLAY_RESET_VERSION]
                wrist_commands = []
            elif command.get('kind') == 'wrist':
                wrist_commands.append(command)
        self._requested_reset_version = requested
        if requested > self.settings.overlay_reset_version:
            self.settings.load()
        if self._pending_reset_version():
            self._wrist_commands = wrist_commands[-8:]
            return
        self._wrist_commands = []
        for command in wrist_commands:
            content = command.get('content')
            side = command.get('side')
            if side not in ('left', 'right', 'both') or content not in ('others', 'self', 'off'):
                continue
            version = command.get(OVERLAY_RESET_VERSION, 0)
            mount = self.settings.get('mount')
            if content == 'off':
                if side == 'both' or mount == f'{side}_wrist':
                    self._set_overlay_visibility(False, version)
            else:
                self._set_overlay_visibility(True, version, mount=mount if side == 'both' else f'{side}_wrist')

    def _pending_reset_version(self):
        version = max(self.settings.overlay_reset_version, getattr(self, '_requested_reset_version', 0))
        return version if version > self.settings.applied_reset_version else 0

    def _world_frame(self, dashboard, now):
        try:
            sample = self.inputs.poll() if self.inputs else tracked_frame(self.system, self.poses)
        except openvr.OpenVRError:
            sample = InputFrame()
        version = self.link.version
        snapshot = self.link.snapshot()
        payload = self._subtitle_payload(snapshot)
        language = self.ui_language(payload)
        link_state = self._link_state()
        toast = link_state['toast']
        spatial = payload.get('spatial')
        payload['spatial'] = dict(spatial if isinstance(spatial, dict) else {},
                                  ocr_provider=self._spatial_ocr_provider(payload))
        if toast.startswith('i18n:confirm.'):
            payload = dict(payload, _confirm_notice=toast[5:])
        keyboard = getattr(self, 'keyboard', None)
        keyboard_open = keyboard is not None and keyboard.open
        capturing = self.spatial is not None and self.spatial.hiding_for_capture
        visible = self.link.vr_mode
        pending_reset = self._pending_reset_version()
        resetting = (pending_reset != 0 and pending_reset == self.settings.overlay_reset_version
                     and visible and not dashboard and not capturing
                     and sample.head is not None and np.isfinite(sample.head).all())
        if resetting:
            self.unified.reset_position()
        self.unified.prepare(
            sample, payload, visible=visible and (not pending_reset or resetting), ui_lang=language,
            version=(version, bool(snapshot), toast),
            scroll=0, dashboard=dashboard, capturing=capturing, keyboard_open=keyboard_open,
            link_state=link_state,
        )
        keyboard_args = dict(unified=self.unified, visible=visible, ui_lang=language, dashboard=dashboard)
        if keyboard is not None:
            keyboard.prepare(sample, payload, capturing=capturing, **keyboard_args)
        was_capturing = capturing
        if self.spatial is not None:
            self.spatial.language = language
            self.spatial.ocr_provider = payload['spatial']['ocr_provider']
            vr_enabled = self.link.vr_overlay_enabled
            self.spatial.step(
                sample, now, dashboard=dashboard or not vr_enabled, unified=self.unified, keyboard=keyboard,
                screenshot_enabled=vr_enabled and (payload.get('toggles') or {}).get('screenshot', True),
            )
            capturing = self.spatial.hiding_for_capture
        else:
            arbitrate_world(sample, now, self.unified, keyboard)
        shown = self.unified.frame(capturing=capturing)
        if resetting and shown and self.settings.mark_reset_applied(pending_reset):
            self.link.acknowledge_reset(pending_reset)
        if keyboard is not None:
            if keyboard.open and (not keyboard_open or (was_capturing and not capturing)):
                keyboard.prepare(sample, payload, capturing=capturing, **keyboard_args)
            keyboard.frame(capturing=capturing)

    # ---------- 主循环 ----------

    def run(self) -> None:
        log.info('VR 附属程序开始运行')
        while True:
            started = time.monotonic()
            if not self.poll_events():
                break
            try:
                self.apply_link_commands()
                if self._history_version != self.link.version:
                    self.update_history()
                dashboard = bool(self.overlay.isDashboardVisible())
                now = time.monotonic()
                self._world_frame(dashboard, now)
            except Exception:
                # 某一帧出错就跳过，别让整个附属程序崩掉
                if started - self._last_loop_error > 10:
                    self._last_loop_error = started
                    log.exception('主循环出错，已跳过这一帧')
            time.sleep(max(0.0, FRAME_INTERVAL - (time.monotonic() - started)))

    def close(self) -> None:
        try:
            if self.spatial is not None:
                self.spatial.close()
        finally:
            try:
                keyboard = getattr(self, 'keyboard', None)
                if keyboard is not None:
                    keyboard.close()
            finally:
                try:
                    self.unified.close()
                finally:
                    self._close_d3d()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manual', action='store_true', help='手动启动：SteamVR 没开就等它开')
    parser.add_argument('--main-url', default='http://127.0.0.1:5001')
    parser.add_argument('--udp-port', type=int, default=5012)
    args = parser.parse_args(argv)

    if FROZEN:
        os.makedirs(DATA_DIR, exist_ok=True)
        os.chdir(os.path.dirname(sys.executable))
    setup_logging()
    try:
        link = MainLink(args.main_url, args.udp_port)
    except AlreadyRunning:
        log.info('已经有一个 VR 附属程序在运行，退出')
        return 0
    link.start()

    if args.manual:
        waited = False
        while not steamvr_running():
            if not waited:
                log.info('等待 SteamVR 启动…')
                waited = True
            time.sleep(3)
        if waited:
            time.sleep(5)   # 刚起来的 SteamVR 给它一点时间

    try:
        openvr.init(openvr.VRApplication_Overlay)
    except Exception as exc:
        log.error('连接 SteamVR 失败: %s', exc)
        link.stop()
        return 1
    try:
        register_with_steamvr()
        app = OverlayApp(link, Settings())
        try:
            link.set_ready(app.settings.applied_reset_version)
            app.run()
        finally:
            app.close()
    finally:
        link.stop()
        try:
            openvr.shutdown()
        except Exception:
            pass
        log.info('VR 附属程序已退出')
    return 0


def run_and_exit(argv=None) -> None:
    """跑 main，然后无论如何都结束进程。

    2026-10-11 真机：崩溃后进程没退干净，挂在后台，再启动就有两个 GanLanVR.exe（现在叫 GanlanTranslateVR.exe）。
    """
    code = 1
    try:
        code = main(argv)
    except BaseException:
        log.exception('VR 附属程序异常退出')
    finally:
        logging.shutdown()
        os._exit(code or 0)


if __name__ == '__main__':
    run_and_exit()
