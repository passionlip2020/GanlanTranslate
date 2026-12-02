"""Stage 3 tests: unified desktop floating overlay, dual desktop+VR auto-launch, and desktop IA."""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
import panel_app  # noqa: E402
import panel_launcher  # noqa: E402
from ui import app as ui_app  # noqa: E402


class _FakeProc:
    def __init__(self):
        self.alive = True

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.alive = False

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.alive = False


def test_panel_app_supports_unified_role():
    assert panel_app._panel_role_from_url("http://127.0.0.1:5001/panel") == "unified"
    assert panel_app._panel_role_from_url("http://127.0.0.1:5001/panel?role=unified") == "unified"
    assert panel_app._panel_role_from_url("http://127.0.0.1:5001/panel?role=others") == "others"
    assert panel_app._panel_window_title("unified", "http://127.0.0.1:5001/panel?ui_lang=zh-CN") == "甘岚翻译 - 悬浮窗"
    assert panel_app._panel_window_title("unified", "http://127.0.0.1:5001/panel?ui_lang=en") == "Ganlan Translate - Overlay"


def test_panel_launcher_unified_default_and_dedup(monkeypatch):
    started = []
    monkeypatch.setattr(panel_launcher, "_panel_processes", [])
    monkeypatch.setattr(panel_launcher, "_last_options", {})
    monkeypatch.setattr(panel_launcher.subprocess, "Popen", lambda cmd: started.append(cmd) or _FakeProc())

    assert panel_launcher.launch_unified_panel(floating_mode=True, panel_width=640)
    assert panel_launcher.running_roles() == {"unified"}
    assert "role=unified" in " ".join(started[0])

    # Second call should not spawn duplicate unified panel
    assert panel_launcher.launch_unified_panel(floating_mode=True, panel_width=640)
    assert len(started) == 1

    assert panel_launcher.close_panel("unified") is True
    assert panel_launcher.running_roles() == set()


def test_open_and_close_unified_panel_routes(monkeypatch):
    started = []
    monkeypatch.setattr(panel_launcher, "_panel_processes", [])
    monkeypatch.setattr(panel_launcher, "_last_options", {})
    monkeypatch.setattr(panel_launcher.subprocess, "Popen", lambda cmd: started.append(cmd) or _FakeProc())
    monkeypatch.setattr(config, "DESKTOP_OVERLAY_ENABLED", False)

    client = ui_app.app.test_client()
    resp = client.post("/api/open-panel", json={"role": "unified", "floating_mode": True})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert body["enabled"] is True
    assert body["role"] == "unified"
    assert config.DESKTOP_OVERLAY_ENABLED is True
    assert panel_launcher.running_roles() == {"unified"}

    close_resp = client.post("/api/close-panel", json={"role": "unified"})
    assert close_resp.status_code == 200
    close_body = close_resp.get_json()
    assert close_body["success"] is True
    assert close_body["enabled"] is False
    assert config.DESKTOP_OVERLAY_ENABLED is False
    assert panel_launcher.running_roles() == set()


def test_startup_auto_launch_opens_both_desktop_and_vr_with_manual_flag(monkeypatch):
    panel_cmds = []
    vr_cmds = []
    monkeypatch.setattr(panel_launcher, "_panel_processes", [])
    monkeypatch.setattr(panel_launcher, "_last_options", {})
    monkeypatch.setattr(config, "DESKTOP_OVERLAY_ENABLED", True)
    monkeypatch.setattr(config, "VR_OVERLAY_ENABLED", True)
    monkeypatch.setattr(ui_app, "_startup_overlays_done", False)

    import subprocess
    import vr_bridge

    monkeypatch.setattr(vr_bridge, "overlay_status", lambda: {"connected": False})

    def fake_popen(cmd, **kwargs):
        if "--manual" in cmd:
            vr_cmds.append((cmd, kwargs))
            return MagicMock()
        panel_cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    result = ui_app._auto_launch_startup_overlays({"role": "unified", "floating_mode": True}, force=True)
    assert result == {"desktop": True, "vr": True}
    assert panel_launcher.running_roles() == {"unified"}
    assert len(panel_cmds) == 1 and "role=unified" in " ".join(panel_cmds[0])
    assert len(vr_cmds) == 1
    assert "--manual" in vr_cmds[0][0]
    panel_launcher.close_all_panels()


def test_desktop_ui_removes_hero_and_defaults_to_compact_home():
    client = ui_app.app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert 'class="hero ' not in html
    assert 'id="page-hero"' not in html
    assert 'id="page-home"' in html
    assert 'id="home-toggle-self"' in html
    assert 'id="home-toggle-others"' in html
    assert 'id="home-toggle-screenshot"' in html
    assert 'id="home-toggle-desktop-overlay"' in html
    assert 'id="home-toggle-vr-overlay"' in html
    assert 'id="desktop-snip-hotkey"' in html
