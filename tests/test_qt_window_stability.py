"""Native frame, Qt visibility bridge, and WebEngine recovery."""
import ctypes
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QUrl, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from qt_ui import main_window


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native frame")
def test_style_rebuild_and_dwm_composition_are_independent(monkeypatch):
    from qt_ui import window_frame as frame

    style = frame.FRAME_STYLE
    native = Mock(GetWindowLongW=Mock(side_effect=lambda *_: style))
    monkeypatch.setattr(frame, "_user32", native)
    extend_shadow = Mock()
    monkeypatch.setattr(frame, "extend_shadow", extend_shadow)

    assert frame.install_frame_style(11, new_handle=True)
    assert not frame.install_frame_style(11, new_handle=False)
    assert not native.SetWindowLongW.called
    assert native.SetWindowPos.call_count == 1

    style &= ~frame.WS_THICKFRAME
    assert frame.install_frame_style(11, new_handle=False)
    assert native.SetWindowLongW.call_args.args[-1] == frame.FRAME_STYLE
    assert native.SetWindowPos.call_count == 2

    msg = frame.wt.MSG(hWnd=11, message=frame.WM_DWMCOMPOSITIONCHANGED)
    assert frame.handle_frame_message(ctypes.addressof(msg), 1.0, Mock()) is None
    extend_shadow.assert_called_once_with(11)
    assert native.SetWindowPos.call_count == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native frame")
def test_hittest_uses_current_hwnd_dpi_and_physical_client_origin(monkeypatch):
    from qt_ui import window_frame as frame

    def get_rect(_hwnd, output):
        ctypes.cast(output, ctypes.POINTER(frame.wt.RECT))[0] = frame.wt.RECT(-200, 100, 0, 300)
        return True

    def to_client(_hwnd, output):
        point = ctypes.cast(output, ctypes.POINTER(frame.wt.POINT))[0]
        point.x += 198
        point.y -= 104
        return True

    native = SimpleNamespace(GetWindowRect=get_rect, ScreenToClient=to_client,
                             IsZoomed=lambda _hwnd: False, GetDpiForWindow=lambda _hwnd: 144)
    monkeypatch.setattr(frame, "_user32", native)
    caption = Mock(return_value=True)

    def hit(x, y):
        msg = frame.wt.MSG(hWnd=7, message=frame.WM_NCHITTEST, lParam=(y << 16) | (x & 0xffff))
        return frame.handle_frame_message(ctypes.addressof(msg), 1.0, caption)

    for x, y, expected in (
        (-193, 107, frame.HTTOPLEFT), (-7, 107, frame.HTTOPRIGHT),
        (-193, 293, frame.HTBOTTOMLEFT), (-7, 293, frame.HTBOTTOMRIGHT),
        (-193, 190, frame.HTLEFT), (-7, 190, frame.HTRIGHT),
        (-100, 107, frame.HTTOP), (-100, 293, frame.HTBOTTOM),
    ):
        assert hit(x, y) == expected
    caption.assert_not_called()
    assert hit(-168, 119) == frame.HTCAPTION
    caption.assert_called_once_with(20.0, 10.0)


@pytest.fixture
def window(qapp, monkeypatch):
    class Page(QObject):
        renderProcessTerminated = Signal(int, int)

        def __init__(self, profile, view):
            super().__init__(view)
            self.setWebChannel = Mock()
            self.setBackgroundColor = Mock()
            self.runJavaScript = Mock()
            self.setVisible = Mock()
            self._lifecycle = main_window._LIFECYCLE.Active
            self.recommendedState = Mock(return_value=main_window._LIFECYCLE.Discarded)

        def lifecycleState(self):
            return self._lifecycle

        def setLifecycleState(self, state):
            self._lifecycle = state

    class View(QWidget):
        loadStarted = Signal()
        loadFinished = Signal(bool)

        def __init__(self, parent):
            super().__init__(parent)
            self.setUrl = Mock()
            self.update = Mock()

        def setPage(self, page):
            self._page = page

        def page(self):
            return self._page

        def settings(self):
            return Mock()

    profile = Mock()
    monkeypatch.setattr(main_window, "persistent_profile", lambda: profile)
    monkeypatch.setattr(main_window, "QWebEngineView", View)
    monkeypatch.setattr(main_window, "_QuietPage", Page)
    monkeypatch.setattr(main_window, "_qwebchannel_script", lambda: None)
    monkeypatch.setattr(main_window.MainWindow, "register_desktop_hotkey", Mock())
    if main_window.FRAMELESS:
        monkeypatch.setattr(main_window, "install_frame_style", Mock(side_effect=lambda hwnd, new_handle: new_handle))
        monkeypatch.setattr(main_window, "extend_shadow", Mock())
        monkeypatch.setattr(main_window.MainWindow, "internalWinId", lambda self: getattr(self, "test_hwnd", 101))
    instance = main_window.MainWindow(url="http://127.0.0.1:5001/")
    yield instance
    instance.release_web_view()
    instance.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_visibility_bridge_and_coalesced_repaint(window, qapp):
    states = []
    window._bridge.stateChanged.connect(lambda payload: states.append(json.loads(payload)))
    view = window.view
    window.show()
    qapp.processEvents()
    assert states[-1]["visible"] and not states[-1]["minimized"]
    view.update.reset_mock()
    if main_window.FRAMELESS:
        main_window.install_frame_style.reset_mock()
        main_window.extend_shadow.reset_mock()

    window.hide()
    assert states[-1]["visible"] is False
    window.show()
    for _ in range(2):
        QCoreApplication.sendEvent(window, QEvent(QEvent.Type.DevicePixelRatioChange))
    qapp.processEvents()
    view.update.assert_called_once()
    window.showMinimized()
    assert states[-1]["minimized"] is True
    window.showNormal()
    qapp.processEvents()
    assert states[-1]["visible"] and not states[-1]["minimized"]
    assert view.update.call_count == 2

    if main_window.FRAMELESS:
        main_window.install_frame_style.assert_not_called()
        main_window.extend_shadow.assert_not_called()
        window.test_hwnd = 102
        QCoreApplication.sendEvent(window, QEvent(QEvent.Type.WinIdChange))
        qapp.processEvents()
        main_window.install_frame_style.assert_called_once_with(102, new_handle=True)
        main_window.extend_shadow.assert_called_once_with(102)


def test_navigation_and_renderer_share_bounded_cancelable_recovery(window):
    view = window.view
    for index, delay in enumerate(main_window._RECOVERY_DELAYS_MS, 1):
        view.loadFinished.emit(False)
        view.page().renderProcessTerminated.emit(1, 2)
        assert window._recovery_timer.isActive()
        assert window._recovery_timer.interval() == delay
        window._recovery_timer.stop()
        window._retry_load()
        assert view.setUrl.call_count == index + 1
        view.setUrl.assert_called_with(QUrl(window._url))
        # A renderer crash right after a successful navigation still spends
        # the same recovery budget.
        view.loadFinished.emit(True)
    view.page().renderProcessTerminated.emit(1, 2)
    assert not window._recovery_timer.isActive()
    window._loaded_at = -1000
    view.loadFinished.emit(False)
    assert window._recovery_timer.isActive()
    window.release_web_view()
    assert not window._recovery_timer.isActive()


@pytest.mark.parametrize("hide", ["close", "showMinimized"])
def test_hidden_window_freezes_and_restores(window, monkeypatch, hide):
    monkeypatch.setattr(main_window, "_FREEZE_DELAY_MS", 5)
    page = window.view.page()
    lifecycle = main_window._LIFECYCLE
    states = []
    window._bridge.stateChanged.connect(lambda payload: states.append((json.loads(payload), page.lifecycleState())))
    window.show()
    getattr(window, hide)()
    assert not window._displayed(states[-1][0])
    assert states[-1][1] == lifecycle.Active
    assert window._freeze_timer.isActive()
    QTest.qWait(40)
    assert page.lifecycleState() == lifecycle.Frozen
    assert window._discard_timer.isActive()

    if hide == "close":
        window.restore_from_tray()
    else:
        window.showNormal()
    assert window._displayed(states[-1][0])
    assert states[-1][1] == lifecycle.Active
    assert not window._discard_timer.isActive()


def test_fast_restore_cancels_freeze_and_rejects_previous_hide_token(window, monkeypatch):
    monkeypatch.setattr(main_window, "_FREEZE_DELAY_MS", 10)
    window.show()
    window.hide()
    old_token = window.chrome_state()["hideToken"]
    assert window._freeze_timer.isActive()
    window.restore_from_tray()
    assert not window._freeze_timer.isActive()
    QTest.qWait(40)
    assert window.view.page().lifecycleState() == main_window._LIFECYCLE.Active
    window.hide()
    window._bridge.reportFreezeReadiness(old_token, False, False)
    assert not window._discard_ready


@pytest.mark.parametrize(
    ("report", "recommended", "can_discard"), [
        (None, "Discarded", False),
        ((True, False), "Discarded", False),
        ((False, True), "Discarded", False),
        ((False, False), "Frozen", False),
        ((False, False), "Discarded", True),
    ],
)
def test_discard_requires_clean_frozen_page_and_qt_recommendation(window, report, recommended, can_discard):
    page = window.view.page()
    lifecycle = main_window._LIFECYCLE
    page.recommendedState.return_value = getattr(lifecycle, recommended)
    window.show()
    window.hide()
    window._freeze_timer.stop()
    window._freeze_page()
    if report is not None:
        window._bridge.reportFreezeReadiness(window.chrome_state()["hideToken"], *report)
    window._discard_page()
    assert page.lifecycleState() == (lifecycle.Discarded if can_discard else lifecycle.Frozen)
    window.restore_from_tray()
    assert page.lifecycleState() == lifecycle.Active


def test_view_page_is_destroyed_before_profile(window, qapp, monkeypatch):
    import qt_ui

    order = []
    window.view.page().destroyed.connect(lambda: order.append("page"))
    monkeypatch.setattr(qt_ui, "_window", window)
    monkeypatch.setattr(qt_ui, "_snip_manager", None)
    monkeypatch.setattr(qt_ui, "_quitting", False)
    monkeypatch.setattr(qt_ui, "_STORAGE_FLUSH_WAIT_MS", 0)
    monkeypatch.setattr(qt_ui, "release_persistent_profile", lambda: order.append("profile"))

    qt_ui._quit_now_into(SimpleNamespace(quit=lambda: order.append("quit")))
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    qapp.processEvents()
    assert order == ["page", "profile", "quit"]


def test_configure_qt_render_env_defaults_to_software_on_windows():
    import qt_ui

    env = {"QTWEBENGINE_CHROMIUM_FLAGS": "--disable-background-networking --disable-gpu"}
    assert qt_ui.configure_qt_render_env(env, platform="win32") is True
    assert env["QT_QUICK_BACKEND"] == "software"
    assert env["QSG_RHI_BACKEND"] == "software"
    assert env["QTWEBENGINE_CHROMIUM_FLAGS"].split() == [
        "--disable-background-networking",
        "--disable-gpu",
        "--disable-gpu-compositing",
    ]

    opt_in = {"GANLAN_ENABLE_GPU": "1"}
    assert qt_ui.configure_qt_render_env(opt_in, platform="win32") is False
    assert "QT_QUICK_BACKEND" not in opt_in
    assert "QSG_RHI_BACKEND" not in opt_in
    assert "QTWEBENGINE_CHROMIUM_FLAGS" not in opt_in

    forced_off = {"GANLAN_ENABLE_GPU": "1", "GANLAN_DISABLE_GPU": "1"}
    assert qt_ui.configure_qt_render_env(forced_off, platform="linux") is True
    assert forced_off["QT_QUICK_BACKEND"] == "software"
    assert "--disable-gpu-compositing" in forced_off["QTWEBENGINE_CHROMIUM_FLAGS"].split()
