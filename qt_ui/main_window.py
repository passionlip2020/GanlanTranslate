"""甘岚翻译 · PySide6 主窗口

原生 Qt 窗口壳，里面用 QtWebEngine 打开 Flask 提供的控制页。
关闭窗口 → 隐藏到托盘；托盘可再打开。

Windows 上不要系统标题栏（2026-10-17 岚：要无头窗口）：网页铺满整个窗口，网页最上面一条能拖动窗口，
最小化 / 最大化 / 关闭按钮在网页右上角（ui/static/js/window-chrome.js），网页通过 QWebChannel 调这里。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QFile, QIODevice, QObject, QPointF, QRectF, QStandardPaths, QUrl, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QCloseEvent, QDesktopServices, QIcon
from PySide6.QtWidgets import QFileDialog, QMainWindow, QVBoxLayout, QWidget

try:
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineScript, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("需要 PySide6 QtWebEngine（完整版 PySide6 / Addons）") from exc

FRAMELESS = sys.platform == "win32"
if FRAMELESS:
    from qt_ui.window_frame import (
        GWL_STYLE, WM_DPICHANGED, WM_STYLECHANGED, extend_shadow, handle_frame_message, install_frame_style,
    )

DEFAULT_UI_URL = "http://127.0.0.1:5001/"
_RECOVERY_DELAYS_MS = (1200, 2500, 5000)
_RECOVERY_STABLE_SECONDS = 30
_FREEZE_DELAY_MS = 500
_DISCARD_DELAY_MS = 15 * 60 * 1000
_LIFECYCLE = QWebEnginePage.LifecycleState

# 网页还没告诉我们之前（还在加载），最上面这么高（逻辑像素）一条先当拖动区
DEFAULT_DRAG_HEIGHT = 46

_SAVE_DIALOG_TITLE = {"zh-CN": "保存文件", "en": "Save file", "ja": "ファイルを保存", "ko": "파일 저장"}
_APP_TITLE = {"zh-CN": "甘岚翻译", "en": "Ganlan Translate", "ja": "甘嵐翻訳", "ko": "간란 번역"}


def _app_title() -> str:
    try:
        import ui_locale
        return ui_locale.pick(_APP_TITLE)
    except Exception:
        return _APP_TITLE["zh-CN"]


def _save_dialog_title() -> str:
    try:
        import ui_locale
        return ui_locale.pick(_SAVE_DIALOG_TITLE)
    except Exception:
        return _SAVE_DIALOG_TITLE["zh-CN"]


def choose_download_path(parent, suggested_name: str) -> str:
    """弹「保存文件」对话框，默认放在「下载」文件夹。取消返回空串。"""
    start_dir = (
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        or os.path.expanduser("~")
    )
    path, _ = QFileDialog.getSaveFileName(
        parent, _save_dialog_title(), os.path.join(start_dir, suggested_name or "download"),
    )
    return path or ""


_PROFILE: Optional[QWebEngineProfile] = None


def persistent_profile() -> QWebEngineProfile:
    """网页存储落盘的 profile（Key、表单设置都在网页的 localStorage 里）。

    Qt 6 的 defaultProfile 是无痕的，以前用它时每次重开程序网页里填的 Key 都会丢。
    有名字的 profile 存在 %APPDATA%\\GanlanTranslate\\甘岚翻译\\QtWebEngine\\GanlanTranslate。
    挂在 QApplication 上，保证比页面活得久。
    """
    global _PROFILE
    if _PROFILE is None:
        from PySide6.QtWidgets import QApplication
        _PROFILE = QWebEngineProfile("GanlanTranslate", QApplication.instance())
    return _PROFILE


def release_persistent_profile() -> None:
    """退出前销毁 profile：Chromium 这时才会把还没写盘的 localStorage 立即写完。"""
    global _PROFILE
    if _PROFILE is not None:
        _PROFILE.deleteLater()
        _PROFILE = None


def is_external_url(url: QUrl) -> bool:
    """本机控制页以外的 http(s) 网址（GitHub、各家 API 控制台）。"""
    return url.scheme() in ("http", "https") and url.host().lower() not in ("127.0.0.1", "localhost", "")


class _ExternalLinkPage(QWebEnginePage):
    """网页里 target=_blank 的链接 / window.open：不在窗口里开新页面，交给系统浏览器。"""

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):  # noqa: N802
        if url.isEmpty() or url.scheme() == "about":
            return True   # 新页面先是空白页，真正的网址随后才来
        if is_external_url(url):
            QDesktopServices.openUrl(url)
        self.deleteLater()
        return False


class _QuietPage(QWebEnginePage):
    """抑制无关控制台噪音，保留页面功能。外部链接用系统浏览器打开（1.1.2「软件信息」页的 GitHub 链接）。"""

    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):  # noqa: N802
        # 开发时可取消注释：
        # print(f"[web] {message} ({sourceID}:{lineNumber})")
        return

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):  # noqa: N802
        if is_main_frame and is_external_url(url):
            QDesktopServices.openUrl(url)
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)

    def createWindow(self, window_type):  # noqa: N802
        return _ExternalLinkPage(self.profile(), self)


def _qwebchannel_script() -> Optional[QWebEngineScript]:
    """把 Qt 自带的 qwebchannel.js 注入网页，网页里才有 QWebChannel。"""
    source = QFile(":/qtwebchannel/qwebchannel.js")
    if not source.open(QIODevice.OpenModeFlag.ReadOnly):
        return None
    script = QWebEngineScript()
    script.setName("ganlan-qwebchannel")
    script.setSourceCode(bytes(source.readAll()).decode("utf-8"))
    source.close()
    script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
    script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
    script.setRunsOnSubFrames(False)
    return script


class _WindowBridge(QObject):
    """网页里的 window-chrome.js 通过 QWebChannel 调这些。"""

    stateChanged = Signal(str)

    def __init__(self, window: "MainWindow"):
        super().__init__(window)
        self._window = window

    @Slot()
    def minimize(self) -> None:
        self._window.showMinimized()

    @Slot()
    def toggleMaximize(self) -> None:  # noqa: N802
        self._window.toggle_maximized()

    @Slot()
    def closeWindow(self) -> None:  # noqa: N802
        self._window.close()

    @Slot(str)
    def setDragRegion(self, payload: str) -> None:  # noqa: N802
        self._window.set_drag_region(payload)

    @Slot(int, bool, bool)
    def reportFreezeReadiness(self, token: int, has_draft: bool, has_pending: bool) -> None:  # noqa: N802
        self._window.report_freeze_readiness(token, has_draft, has_pending)

    @Slot(result=str)
    def state(self) -> str:
        return json.dumps(self._window.chrome_state())


class MainWindow(QMainWindow):
    def __init__(
        self,
        url: str = DEFAULT_UI_URL,
        on_quit: Optional[Callable[[], None]] = None,
        hide_on_close: bool = True,
        on_hidden: Optional[Callable[[], None]] = None,
        **_kwargs,
    ):
        super().__init__()
        self._on_quit = on_quit
        self._hide_on_close = hide_on_close
        self._on_hidden = on_hidden
        self._quit_requested = False
        self._url = url
        # 网页最上面能拖动窗口的那一条：高度 + 里面不能拖的按钮（网页坐标）
        self._drag_height = float(DEFAULT_DRAG_HEIGHT)
        self._drag_holes: list[QRectF] = []
        self.view: Optional[QWebEngineView] = None
        self._frame_hwnd = 0
        self._hotkey_hwnd = 0
        self._desktop_hotkey_id = 0x474C
        self._desktop_hotkey = None
        self._last_chrome_state = None
        self._recovery_attempts = 0
        self._loaded_at = None
        self._retry_on_show = False
        self._hide_token = 0
        self._discard_ready = False

        self._frame_timer = QTimer(self, singleShot=True)
        self._frame_timer.timeout.connect(self._sync_native_frame)
        self._repaint_timer = QTimer(self, singleShot=True)
        self._repaint_timer.timeout.connect(self._update_view)
        self._recovery_timer = QTimer(self, singleShot=True)
        self._recovery_timer.timeout.connect(self._retry_load)
        self._freeze_timer = QTimer(self, singleShot=True)
        self._freeze_timer.timeout.connect(self._freeze_page)
        self._discard_timer = QTimer(self, singleShot=True)
        self._discard_timer.timeout.connect(self._discard_page)

        self.setWindowTitle(_app_title())
        self.resize(960, 680)
        self.setMinimumSize(800, 560)
        self._set_icon()
        if FRAMELESS:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.FramelessWindowHint)

        # Match the shell before the first web frame.
        self.setStyleSheet("QMainWindow { background: #FBFCFA; }")

        central = QWidget()
        central.setObjectName("windowFrame")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._frame_layout = layout
        self._sync_frame_border()

        self.view = QWebEngineView(central)
        profile = persistent_profile()
        # QtWebEngine 默认把网页里的下载直接丢掉（导出预设会显示成功但没有文件），这里接住
        profile.downloadRequested.connect(self._on_download_requested)
        page = _QuietPage(profile, self.view)
        self._bridge = _WindowBridge(self)
        self._channel = QWebChannel(page)
        self._channel.registerObject("ganlanWindow", self._bridge)
        page.setWebChannel(self._channel)
        script = _qwebchannel_script()
        if script is not None:
            page.scripts().insert(script)
        page.setBackgroundColor(QColor("#FBFCFA"))
        self.view.setPage(page)

        settings = self.view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.ShowScrollBars, True)
        # 不显示默认右键「检查」类菜单感（仍保留输入框粘贴等）
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

        layout.addWidget(self.view)
        self.setCentralWidget(central)

        self.view.loadStarted.connect(self._on_load_started)
        self.view.loadFinished.connect(self._on_load_finished)
        page.renderProcessTerminated.connect(self._schedule_recovery)
        self.view.setUrl(QUrl(self._url))

        if FRAMELESS:
            self.winId()
            self._sync_native_frame()

        try:
            import config as _app_config
            self.register_desktop_hotkey(getattr(_app_config, "DESKTOP_SNIP_HOTKEY", "Alt+Shift+Q"))
        except Exception:
            pass

    def register_desktop_hotkey(self, hotkey: str) -> bool:
        """注册桌面拉框截屏翻译全局热键（Win32 RegisterHotKey，无需额外钩子库）。"""
        if sys.platform != "win32":
            return False
        self.unregister_desktop_hotkey()
        self._desktop_hotkey = hotkey
        try:
            import ctypes
            from desktop_snip import resolve_hotkey

            mods, vk = resolve_hotkey(hotkey)
            hwnd = int(self.winId())
            if ctypes.windll.user32.RegisterHotKey(hwnd, self._desktop_hotkey_id, mods, vk):
                self._hotkey_hwnd = hwnd
                return True
        except Exception as exc:
            print(f"[desktop-snip] 注册全局热键 {hotkey!r} 失败: {exc!r}")
        return False

    def unregister_desktop_hotkey(self) -> None:
        if sys.platform != "win32" or not self._hotkey_hwnd:
            return
        try:
            import ctypes
            ctypes.windll.user32.UnregisterHotKey(self._hotkey_hwnd, self._desktop_hotkey_id)
        except Exception:
            pass
        self._hotkey_hwnd = 0

    def _sync_native_frame(self) -> None:
        hwnd = int(self.internalWinId() or 0)
        if not hwnd or self._quit_requested:
            return
        new_handle = self._frame_hwnd != hwnd
        self._frame_hwnd = hwnd
        if install_frame_style(hwnd, new_handle=new_handle):
            extend_shadow(hwnd)
        if new_handle and self._desktop_hotkey and self._hotkey_hwnd != hwnd:
            self.register_desktop_hotkey(self._desktop_hotkey)

    def event(self, event):  # noqa: N802
        result = super().event(event)
        kind = event.type()
        if FRAMELESS and kind == QEvent.Type.WinIdChange and hasattr(self, "_frame_timer"):
            if not self.internalWinId():
                self._frame_hwnd = 0
                self.unregister_desktop_hotkey()
            self._frame_timer.start(0)
        elif kind == QEvent.Type.DevicePixelRatioChange and hasattr(self, "_repaint_timer"):
            self._queue_view_update()
        return result

    # --- 无标题栏与全局热键 -------------------------------------------------
    def nativeEvent(self, event_type, message):  # noqa: N802
        if sys.platform == "win32" and bytes(event_type) == b"windows_generic_MSG":
            try:
                import ctypes
                from ctypes import wintypes

                msg = wintypes.MSG.from_address(int(message))
                if FRAMELESS and not self._quit_requested:
                    if msg.message == WM_STYLECHANGED and wintypes.LONG(msg.wParam).value == GWL_STYLE:
                        self._frame_timer.start(0)
                    elif msg.message == WM_DPICHANGED:
                        self._queue_view_update()
                if msg.message == 0x0312 and int(msg.wParam) == self._desktop_hotkey_id:
                    import config as _app_config
                    if bool(getattr(_app_config, "SCREENSHOT_TRANSLATION_ENABLED", True)):
                        from qt_ui import trigger_desktop_snip
                        trigger_desktop_snip()
                    return True, 0
            except Exception:
                pass
            if FRAMELESS:
                result = handle_frame_message(message, self.devicePixelRatioF(), self._is_drag_point)
                if result is not None:
                    return True, result
        return super().nativeEvent(event_type, message)

    def showEvent(self, event) -> None:  # noqa: N802
        if not self.isMinimized():
            self._activate_page()
        super().showEvent(event)
        self._push_chrome_state()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._push_chrome_state()

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.WindowStateChange and self._displayed(self.chrome_state()):
            self._activate_page()
        super().changeEvent(event)
        if event.type() in (QEvent.Type.WindowStateChange, QEvent.Type.ActivationChange):
            self._push_chrome_state()

    def restore_from_tray(self) -> None:
        self._activate_page()
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()

    def toggle_maximized(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def chrome_state(self) -> dict:
        return {
            "maximized": self.isMaximized(), "active": self.isActiveWindow(),
            "visible": self.isVisible() and not self._quit_requested,
            "minimized": self.isMinimized(), "frameless": FRAMELESS, "hideToken": self._hide_token,
        }

    def set_drag_region(self, payload: str) -> None:
        """网页报来的拖动区：{"height": 32, "holes": [[x, y, w, h], ...]}（网页坐标，= 网页控件里的逻辑像素）。"""
        try:
            data = json.loads(payload)
            height = max(0.0, min(float(data.get("height", 0)), 200.0))
            holes = [QRectF(float(x), float(y), float(w), float(h)) for x, y, w, h in data.get("holes", [])[:200]]
        except (TypeError, ValueError):
            return
        self._drag_height = height
        self._drag_holes = holes

    def _reset_drag_region(self) -> None:
        self._drag_height = float(DEFAULT_DRAG_HEIGHT)
        self._drag_holes = []

    def _is_drag_point(self, x: float, y: float) -> bool:
        if self.view is None:
            return False
        point = self.view.mapFrom(self, QPointF(x, y))
        if not QRectF(self.view.rect()).contains(point) or point.y() >= self._drag_height:
            return False
        return not any(hole.contains(point) for hole in self._drag_holes)

    @staticmethod
    def _displayed(state: dict) -> bool:
        return state["visible"] and not state["minimized"]

    def _push_chrome_state(self) -> None:
        if self.view is None or not hasattr(self, "_bridge"):
            return
        state = self.chrome_state()
        previous = self._last_chrome_state
        if state == previous:
            return
        displayed = self._displayed(state)
        display_changed = previous is None or displayed != self._displayed(previous)
        if display_changed and not displayed:
            self._hide_token += 1
            self._discard_ready = False
            state["hideToken"] = self._hide_token
        self._last_chrome_state = state
        self._bridge.stateChanged.emit(json.dumps(state))
        if displayed:
            if display_changed:
                self.view.page().setVisible(True)
                self._queue_view_update()
        else:
            self._repaint_timer.stop()
            if display_changed and not self._quit_requested:
                self.view.page().setVisible(False)
                self._freeze_timer.start(_FREEZE_DELAY_MS)

    def _activate_page(self) -> None:
        self._freeze_timer.stop()
        self._discard_timer.stop()
        self._discard_ready = False
        if self.view is None or self._quit_requested:
            return
        page = self.view.page()
        if page.lifecycleState() != _LIFECYCLE.Active:
            page.setLifecycleState(_LIFECYCLE.Active)
        if self._retry_on_show:
            self._retry_on_show = False
            self._recovery_timer.start(0)

    def _freeze_page(self) -> None:
        if self.view is None or self._quit_requested or self._displayed(self.chrome_state()):
            return
        page = self.view.page()
        page.setVisible(False)
        if page.lifecycleState() == _LIFECYCLE.Active:
            page.setLifecycleState(_LIFECYCLE.Frozen)
        if page.lifecycleState() == _LIFECYCLE.Frozen:
            self._discard_timer.start(_DISCARD_DELAY_MS)

    def report_freeze_readiness(self, token: int, has_draft: bool, has_pending: bool) -> None:
        if token == self._hide_token and not self._displayed(self.chrome_state()):
            self._discard_ready = not has_draft and not has_pending

    def _discard_page(self) -> None:
        if (not self._discard_ready or self._quit_requested or self.view is None
                or self._displayed(self.chrome_state())):
            return
        page = self.view.page()
        if page.lifecycleState() == _LIFECYCLE.Frozen and page.recommendedState() == _LIFECYCLE.Discarded:
            page.setLifecycleState(_LIFECYCLE.Discarded)

    def _queue_view_update(self) -> None:
        if self.view is not None and self._displayed(self.chrome_state()):
            self._repaint_timer.start(0)

    def _update_view(self) -> None:
        if self.view is not None and self._displayed(self.chrome_state()):
            self.view.update()

    def _sync_frame_border(self) -> None:
        """网页铺满整个窗口，四周不留边。

        以前没最大化时四周留 1px 深绿描边（WINDOW_BORDER），1.1.2 岚：「窗口边框有一圈深绿色细描边，删掉」。
        窗口外面的阴影还是系统画的（window_frame 里 DwmExtendFrameIntoClientArea）。
        """
        frame = self._frame_layout.parentWidget()
        self._frame_layout.setContentsMargins(0, 0, 0, 0)
        frame.setStyleSheet("#windowFrame { background: #FBFCFA; }")

    def _on_download_requested(self, download) -> None:
        """网页里的下载（导出预设等）：让用户选保存位置。"""
        path = choose_download_path(self, download.downloadFileName())
        if not path:
            download.cancel()
            return
        download.setDownloadDirectory(os.path.dirname(path))
        download.setDownloadFileName(os.path.basename(path))
        download.accept()

    def _set_icon(self) -> None:
        icon_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

    def _on_load_started(self) -> None:
        self._hide_token += 1
        self._discard_ready = False
        self._reset_drag_region()
        self._push_chrome_state()

    def _on_load_finished(self, ok: bool) -> None:
        if not ok:
            self._schedule_recovery()
        elif self.view is not None and not self._quit_requested:
            self._recovery_timer.stop()
            self._loaded_at = time.monotonic()
            self.view.page().runJavaScript(
                "document.documentElement.style.overflowY='auto';"
                "document.body && (document.body.style.margin='0');"
            )

    def _schedule_recovery(self, *_args) -> None:
        if self._quit_requested or self.view is None or self._recovery_timer.isActive():
            return
        if self._loaded_at is not None and time.monotonic() - self._loaded_at >= _RECOVERY_STABLE_SECONDS:
            self._recovery_attempts = 0
        self._loaded_at = None
        if self._recovery_attempts < len(_RECOVERY_DELAYS_MS):
            self._recovery_timer.start(_RECOVERY_DELAYS_MS[self._recovery_attempts])

    def _retry_load(self) -> None:
        if self.view is not None and not self._quit_requested:
            if self.view.page().lifecycleState() != _LIFECYCLE.Active:
                self._retry_on_show = True
                return
            self._recovery_attempts += 1
            self.view.setUrl(QUrl(self._url))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._quit_requested:
            event.accept()
            return
        if not self._hide_on_close:
            # 托盘没起来：隐藏了就找不回来，按 × 直接退出
            event.accept()
            self._quit_requested = True
            if self._on_quit:
                self._on_quit()
            return
        # 按 × 只隐藏到托盘，程序继续运行；从托盘「打开控制面板」或再次打开程序都能叫回来
        self.hide()
        event.ignore()
        if self._on_hidden:
            try:
                self._on_hidden()
            except Exception:
                pass

    def release_web_view(self) -> None:
        """退出前销毁网页（页面是 view 的子对象，一起删），profile 要等页面没了再删。"""
        self._quit_requested = True
        self.unregister_desktop_hotkey()
        self._recovery_timer.stop()
        self._frame_timer.stop()
        self._freeze_timer.stop()
        self._discard_timer.stop()
        self.hide()
        self._repaint_timer.stop()
        if self.view is not None:
            self.view.deleteLater()
            self.view = None


def load_app_icon() -> QIcon:
    icon_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icon.ico")
    if os.path.exists(icon_path):
        return QIcon(icon_path)
    return QIcon()
