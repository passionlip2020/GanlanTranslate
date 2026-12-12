"""主程序 → SteamVR 附属程序（vr_overlay/）的数据推送。

VR_OVERLAY_ENABLED 开启时走本机 UDP（127.0.0.1:VR_OVERLAY_UDP_PORT），
内容变了立刻发，没变也每秒发一次心跳，附属程序晚启动也能马上拿到最新状态。

反方向（附属程序改设置、启停模式）走 Flask 的 HTTP 接口，见 ui/app.py 的 /api/vr/*。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Callable, Optional

import config
from vr_overlay.settings import APPLIED_RESET_VERSION, reset_version

SEND_INTERVAL = 0.15
HEARTBEAT_INTERVAL = 1.0
MAX_DATAGRAM = 60000

# 附属程序最近一次 /api/vr/hello 的时间和信息
_overlay_seen_at = 0.0
_overlay_info: dict = {}
_lock = threading.Lock()


def mark_overlay_seen(info: Optional[dict] = None) -> None:
    global _overlay_seen_at, _overlay_info
    with _lock:
        _overlay_seen_at = time.time()
        if isinstance(info, dict):
            _overlay_info = dict(info)


def overlay_status() -> dict:
    with _lock:
        age = time.time() - _overlay_seen_at if _overlay_seen_at else None
        connected = age is not None and age < 6.0
        reported_ready = _overlay_info.get('ready') is True
        return {
            'connected': connected,
            'ready': connected and reported_ready,
            APPLIED_RESET_VERSION: reset_version(_overlay_info.get(APPLIED_RESET_VERSION)) if reported_ready else 0,
            'last_seen_ago': round(age, 1) if age is not None else None,
            'info': dict(_overlay_info),
        }


def _encode(payload: dict) -> bytes:
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')

    data = encode(payload)
    if len(data) <= MAX_DATAGRAM:
        return data
    # 太大就逐步砍掉旧内容（UDP 单包上限）
    trimmed = dict(payload)
    others = dict(trimmed.get('others') or {})
    history = list(others.get('lines') or [])
    while history and len(data) > MAX_DATAGRAM:
        history = history[1:]
        others['lines'] = history
        trimmed['others'] = others
        data = encode(trimmed)
    if len(data) <= MAX_DATAGRAM:
        return data
    own = dict(trimmed.get('self') or {})
    for key in ('original', 'translated', 'reverse_translated'):
        own.pop(key, None)
    trimmed['self'] = own
    data = encode(trimmed)
    if len(data) <= MAX_DATAGRAM:
        return data
    if own.get('pending'):
        # The receiver fetches this exact version before enabling its buttons.
        own.update(pending='', pending_correction={}, pending_http=True)
    if own.get('dictation_preview'):
        own.update(dictation_preview='', dictation_preview_http=True)
    data = encode(trimmed)
    return data


class VRBridge:
    def __init__(self, payload_provider: Callable[[], dict]):
        self._provider = payload_provider
        self._sock: Optional[socket.socket] = None
        self._lifecycle_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._wake = threading.Event()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            thread = threading.Thread(target=self._run, name='vr-bridge', daemon=True)
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                raise

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            self._wake.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
            with self._lifecycle_lock:
                if self._thread is thread:
                    self._thread = None

    def _run(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except OSError as exc:
            print(f'[VR] 创建推送套接字失败: {exc}')
            return
        with self._lifecycle_lock:
            self._sock = sock
        try:
            self._send_loop(sock)
        finally:
            sock.close()
            with self._lifecycle_lock:
                if self._sock is sock:
                    self._sock = None

    def _send_loop(self, sock: socket.socket) -> None:
        last_data = b''
        last_sent = 0.0
        while not self._stop.is_set():
            self._wake.wait(SEND_INTERVAL)
            self._wake.clear()
            if self._stop.is_set():
                break
            if not bool(getattr(config, 'VR_OVERLAY_ENABLED', True)):
                last_data = b''
                continue
            try:
                payload = self._provider()
            except Exception as exc:
                print(f'[VR] 生成推送数据失败: {exc}')
                continue
            if self._stop.is_set():
                break
            # 时间戳不参与「有没有变化」的比较
            body = _encode(payload)
            now = time.time()
            if body == last_data and now - last_sent < HEARTBEAT_INTERVAL:
                continue
            try:
                port = int(getattr(config, 'VR_OVERLAY_UDP_PORT', 5012))
                sock.sendto(body, ('127.0.0.1', port))
            except OSError:
                # 附属程序没开时 Windows 可能报 10054，忽略
                pass
            last_data = body
            last_sent = now


_bridge: Optional[VRBridge] = None


def start_bridge(payload_provider: Callable[[], dict]) -> VRBridge:
    global _bridge
    with _lock:
        if _bridge is None:
            _bridge = VRBridge(payload_provider)
        bridge = _bridge
    bridge.start()
    return bridge


def stop_bridge() -> None:
    with _lock:
        bridge = _bridge
    if bridge is not None:
        bridge.stop()


def request_update() -> None:
    with _lock:
        if _bridge is not None:
            _bridge._wake.set()
