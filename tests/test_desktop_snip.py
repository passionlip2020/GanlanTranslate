"""Stage 4 tests: desktop snip-box region capture, hotkey parsing, OCR/translation reuse, and in-place overlay."""
from __future__ import annotations

import base64
from concurrent.futures import Future
from io import BytesIO
import os
import sys

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PySide6.QtCore import QEvent, QPointF, QRect, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import config  # noqa: E402
import desktop_snip  # noqa: E402
from qt_ui.snip_overlay import DesktopSnipManager, DesktopSpatialResultOverlay, MAX_PINNED_SNIPS  # noqa: E402
from ui import app as ui_app  # noqa: E402
from vr_overlay.local_ocr import OcrBox  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_parse_and_resolve_hotkey():
    mods, vk = desktop_snip.parse_hotkey("Alt+Shift+Q")
    assert mods == (desktop_snip.MOD_ALT | desktop_snip.MOD_SHIFT | desktop_snip.MOD_NOREPEAT)
    assert vk == ord("Q")

    mods2, vk2 = desktop_snip.parse_hotkey("Ctrl+Alt+S")
    assert mods2 == (desktop_snip.MOD_CONTROL | desktop_snip.MOD_ALT | desktop_snip.MOD_NOREPEAT)
    assert vk2 == ord("S")

    # Standalone function key allowed; bare letter rejected -> falls back to default Alt+Shift+Q
    mods_fn, vk_fn = desktop_snip.parse_hotkey("F8")
    assert mods_fn == desktop_snip.MOD_NOREPEAT
    assert vk_fn == 0x77
    assert desktop_snip.parse_hotkey("Q") is None
    assert desktop_snip.resolve_hotkey("invalid+++key") == (
        desktop_snip.MOD_ALT | desktop_snip.MOD_SHIFT | desktop_snip.MOD_NOREPEAT,
        ord("Q"),
    )


def test_compute_crop_box_handles_negative_origin_and_high_dpi():
    # Secondary monitor at (-1920, 0) with 150% DPI scaling
    box = desktop_snip.compute_crop_box(
        selection_rect=(-1820, 100, 200, 120),
        canvas_origin=(-1920, 0),
        scale=1.5,
        image_size=(2880, 1620),
    )
    assert box == (150, 150, 450, 330)


def test_normalize_block_quad_pixel_normalized_and_fallback():
    px_quad = desktop_snip.normalize_block_quad([[40, 20], [200, 20], [200, 80], [40, 80]], 400, 200)
    assert px_quad == [[0.1, 0.1], [0.5, 0.1], [0.5, 0.4], [0.1, 0.4]]

    norm_quad = desktop_snip.normalize_block_quad([[0.2, 0.3], [0.8, 0.3], [0.8, 0.6], [0.2, 0.6]], 400, 200)
    assert norm_quad == [[0.2, 0.3], [0.8, 0.3], [0.8, 0.6], [0.2, 0.6]]

    fallback = desktop_snip.normalize_block_quad(None, 400, 200, fallback_index=1, fallback_count=2)
    assert len(fallback) == 4
    assert 0.0 <= fallback[0][1] < fallback[2][1] <= 1.0


def test_translate_desktop_snip_cloud_and_local_paths(monkeypatch):
    img = Image.new("RGB", (320, 180), color=(240, 240, 240))

    class _FakeRuntime:
        def __init__(self, result):
            self._result = result
            self.calls = []

        def submit(self, *, blocks=None, image=None, deadline=None):
            self.calls.append((blocks, image))
            fut = Future()
            fut.set_result(self._result)
            return fut

    # Cloud OCR path (matches real SpatialTranslationRuntime tuple return: (target_lang, {"items": [...]}))
    monkeypatch.setattr(config, "SPATIAL_OCR_PROVIDER", "cloud")
    cloud_rt = _FakeRuntime((
        "zh-CN",
        {"items": [{"quad": ((0.1, 0.1), (0.5, 0.1), (0.5, 0.3), (0.1, 0.3)), "text": "Hello", "translation": "你好"}]},
    ))
    res_cloud = desktop_snip.translate_desktop_snip(img, cloud_rt)
    assert res_cloud["success"] is True
    assert res_cloud["provider"] == "cloud"
    assert res_cloud["target_language"] == "zh-CN"
    assert len(res_cloud["blocks"]) == 1
    assert res_cloud["blocks"][0]["original"] == "Hello"
    assert res_cloud["blocks"][0]["translated"] == "你好"
    assert res_cloud["blocks"][0]["quad"] == [[0.1, 0.1], [0.5, 0.1], [0.5, 0.3], [0.1, 0.3]]
    assert cloud_rt.calls[0][1] is not None

    # Local RapidOCR path (matches real SpatialTranslationRuntime tuple return: (target_lang, {"translations": [...]}))
    monkeypatch.setattr(config, "SPATIAL_OCR_PROVIDER", "local")

    class _FakeLocalOcr:
        def recognize(self, _image):
            return [OcrBox(((64.0, 36.0), (256.0, 36.0), (256.0, 90.0), (64.0, 90.0)), "World", 0.99)]

    local_rt = _FakeRuntime(("zh-CN", {"translations": ["世界"]}))
    res_local = desktop_snip.translate_desktop_snip(img, local_rt, ocr_engine=_FakeLocalOcr())
    assert res_local["success"] is True
    assert res_local["provider"] == "local"
    assert res_local["target_language"] == "zh-CN"
    assert res_local["blocks"][0]["original"] == "World"
    assert res_local["blocks"][0]["translated"] == "世界"
    assert res_local["blocks"][0]["quad"] == [[0.2, 0.2], [0.8, 0.2], [0.8, 0.5], [0.2, 0.5]]


def test_result_overlay_toggle_copy_and_pin_cap(qapp):
    overlay = DesktopSpatialResultOverlay(QRect(100, 100, 320, 180))
    overlay.set_result({
        "success": True,
        "blocks": [
            {"quad": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.4], [0.1, 0.4]], "original": "Hello", "translated": "你好"},
        ],
    })
    assert len(overlay.blocks) == 1
    assert overlay.show_original is False
    assert overlay.copy_all_text() == "你好"
    overlay.toggle_original()
    assert overlay.show_original is True
    assert overlay.copy_all_text() == "Hello"
    overlay.close()

    # Manager caps concurrent pinned overlays to MAX_PINNED_SNIPS
    class _IdleRuntime:
        def submit(self, **_kwargs):
            fut = Future()
            fut.set_result({"blocks": [], "target_language": "zh-CN"})
            return fut

    mgr = DesktopSnipManager(lambda: _IdleRuntime())
    img = Image.new("RGB", (64, 64), color=(10, 10, 10))
    for i in range(MAX_PINNED_SNIPS + 2):
        mgr._on_region_selected(QRect(50 + i * 20, 80, 200, 120), img)
    assert len(mgr._overlays) == MAX_PINNED_SNIPS
    mgr.close_all()
    assert len(mgr._overlays) == 0


def test_result_hover_tooltip_is_bilingual_and_hides_on_unhover_drag_or_close(qapp):
    overlay = DesktopSpatialResultOverlay(QRect(100, 100, 320, 180))
    tooltip = overlay._tooltip
    overlay.set_result({"success": True, "blocks": [
        {"quad": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.4], [0.1, 0.4]], "original": "Hello", "translated": "你好"},
    ]})
    overlay.show()
    center = overlay._block_rect(overlay.blocks[0]).center()
    outside = QPointF(5, center.y())
    no_button = Qt.MouseButton.NoButton
    left = Qt.MouseButton.LeftButton

    def mouse(event_type, pos, button=no_button, buttons=no_button):
        event = QMouseEvent(event_type, pos, QPointF(overlay.mapToGlobal(pos.toPoint())),
                            button, buttons, Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(overlay, event)

    try:
        mouse(QEvent.Type.MouseMove, center)
        assert tooltip.isVisible() and tooltip.isWindow()
        assert tooltip.windowFlags() & Qt.WindowType.WindowTransparentForInput
        assert [section[4] for section in tooltip._sections] == ["Hello", "你好"]
        assert tooltip.screen().availableGeometry().contains(tooltip.geometry())
        mouse(QEvent.Type.MouseMove, outside)
        assert not tooltip.isVisible()
        mouse(QEvent.Type.MouseMove, center)
        assert tooltip.isVisible()
        mouse(QEvent.Type.MouseButtonPress, center, left, left)
        mouse(QEvent.Type.MouseMove, center, buttons=left)
        assert not tooltip.isVisible()
        mouse(QEvent.Type.MouseButtonRelease, center, left)
        mouse(QEvent.Type.MouseMove, center)
        assert tooltip.isVisible()
    finally:
        overlay.close()
    assert not tooltip.isVisible()


def test_desktop_snip_flask_routes(monkeypatch):
    client = ui_app.app.test_client()
    triggered = []
    monkeypatch.setattr(ui_app, "_desktop_snip_handler", lambda: triggered.append(True) or True)

    monkeypatch.setattr(config, "SCREENSHOT_TRANSLATION_ENABLED", False)
    r_off = client.post("/api/desktop/snip")
    assert r_off.status_code == 409
    assert not triggered

    monkeypatch.setattr(config, "SCREENSHOT_TRANSLATION_ENABLED", True)
    r_on = client.post("/api/desktop/snip")
    assert r_on.status_code == 200
    assert triggered == [True]

    # Test /api/desktop/snip-translate route
    buf = BytesIO()
    Image.new("RGB", (100, 60), color=(255, 255, 255)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    monkeypatch.setattr(
        desktop_snip,
        "translate_desktop_snip",
        lambda _img, _rt: {
            "success": True,
            "provider": "cloud",
            "target_language": "zh-CN",
            "width": 100,
            "height": 60,
            "blocks": [{"quad": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.5], [0.1, 0.5]], "original": "Hi", "translated": "嗨"}],
        },
    )
    r_tr = client.post("/api/desktop/snip-translate", json={"image_b64": b64})
    assert r_tr.status_code == 200
    assert r_tr.get_json()["blocks"][0]["translated"] == "嗨"
