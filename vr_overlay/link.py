"""和主程序（Flask，127.0.0.1:5001）的连接。

- 收：VR 悬浮窗启用时，主程序用 UDP 推送字幕状态（vr_bridge.py）。
- 发：翻译开关、译文语言与空间截图翻译等操作走 HTTP。
- 每 2 秒 POST /api/vr/hello 报到并同步 VR 悬浮窗开关。
"""

from __future__ import annotations

import json
import logging
import queue
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from shared.draft_edit import edit_source
from .settings import APPLIED_RESET_VERSION, OVERLAY_RESET_VERSION, reset_version

APP_VERSION = '1.1.3'

_DRAFT_FIELDS = (
    'pending', 'pending_id', 'pending_revision', 'pending_correction',
    'pending_manual', 'confirm_status', 'pending_http',
    'dictation_status', 'dictation_preview', 'dictation_preview_http',
)


def spatial_ocr_provider(payload):
    spatial = payload.get('spatial')
    provider = spatial.get('ocr_provider') if isinstance(spatial, dict) else None
    return provider if provider in ('local', 'cloud') else None


class AlreadyRunning(RuntimeError):
    pass


def request_json(base_url, path, body=None, timeout=5.0):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(base_url.rstrip('/') + path, data=data,
                                 method='POST' if body is not None else 'GET',
                                 headers={'Content-Type': 'application/json'})
    try:
        open_url = urllib.request.urlopen
        if urllib.parse.urlsplit(base_url).hostname in ('localhost', '127.0.0.1', '::1'):
            open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        with open_url(req, timeout=timeout) as resp:
            text = resp.read().decode('utf-8', 'replace')
            parsed = json.loads(text) if text else {}
            if not isinstance(parsed, dict):
                return False, {'_http_status': resp.status}
            if path == '/api/vr/spatial-translate':
                parsed['_http_status'] = resp.status
            return bool(parsed.get('success', True)), parsed
    except urllib.error.HTTPError as exc:
        try:
            parsed = json.loads(exc.read().decode('utf-8', 'replace'))
        except Exception:
            parsed = {'message': f'HTTP {exc.code}'}
        if not isinstance(parsed, dict):
            parsed = {}
        return False, {**parsed, '_http_status': exc.code}
    except Exception:
        return False, {'message': 'i18n:toast.unreachable', 'error_code': 'network_error'}


class SpatialTranslationLink:
    """A separate HTTP worker. Retain the newest pending request during a running one."""

    def __init__(self, request):
        self._request = request
        self._pending = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._submit_lock = threading.Lock()

    def start(self):
        threading.Thread(target=self._run, name='vr-spatial-translation', daemon=True).start()

    def stop(self):
        self._stop.set()

    def spatial_translate(self, capture_id, payload, callback):
        body = dict(payload) if isinstance(payload, dict) else {'blocks': list(payload)}
        body['capture_id'] = capture_id
        with self._submit_lock:
            try:
                discarded = self._pending.get_nowait()
            except queue.Empty:
                discarded = None
            self._pending.put_nowait((capture_id, body, callback))
        if discarded is not None:
            discarded[2](False, {'capture_id': discarded[0]})

    def _run(self):
        while not self._stop.is_set():
            try:
                _, body, callback = self._pending.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                ok, data = self._request('/api/vr/spatial-translate', body, timeout=90.0)
            except Exception:
                ok, data = False, {'error_code': 'network_error'}
            if not self._stop.is_set():
                try:
                    callback(ok, data)
                except Exception:
                    logging.getLogger(__name__).warning('Spatial translation callback failed')


class MainLink:
    def __init__(self, base_url: str = 'http://127.0.0.1:5001', udp_port: int = 5012):
        self.base_url = base_url.rstrip('/')
        self.udp_port = udp_port
        self.payload: dict = {}
        self.payload_at = 0.0
        self.version = 0              # 收到新内容就 +1，渲染用来判断要不要重画
        self.hello_ok_at = 0.0
        self.display_mode = 'desktop'
        self.vr_overlay_enabled = True
        self._vr_enabled_at = 0
        self.toast = ''
        self.toast_at = 0.0
        self.busy: set = set()        # 正在执行的操作（按钮显示「…」）
        self._lock = threading.Lock()
        self._actions: "queue.Queue[tuple]" = queue.Queue()
        self._self_actions: "queue.Queue[tuple]" = queue.Queue()
        self._cursor_edits = []
        self._inflight_cursor_edit = None
        self._self_action_at = 0
        self._spatial_ocr_pending = None
        self.last_spatial_ocr_provider: str | None = None
        self._commands: list = []     # 主程序推来的命令（比如语音控制「左手显示屏幕」），主循环取走执行
        self._command_seq = 0
        self._reset_version = 0
        self._ready = False
        self._applied_reset_version = 0
        self._stop = threading.Event()
        self._sock = self._bind_udp()
        self._spatial = SpatialTranslationLink(self.request)

    # ---------- 启动 ----------

    def _bind_udp(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(('127.0.0.1', self.udp_port))
        except OSError as exc:
            sock.close()
            # 端口被占 = 已经有一个附属程序在跑（单实例）
            raise AlreadyRunning(f'UDP {self.udp_port} 已被占用') from exc
        sock.settimeout(0.5)
        return sock

    def start(self) -> None:
        self._spatial.start()
        for target, name in ((self._recv_loop, 'vr-recv'), (self._hello_loop, 'vr-hello'),
                             (self._action_loop, 'vr-actions'), (self._self_action_loop, 'vr-self-actions')):
            threading.Thread(target=target, name=name, daemon=True).start()

    def stop(self) -> None:
        self._spatial.stop()
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass

    def set_ready(self, applied_reset_version):
        with self._lock:
            self._ready = True
            self._applied_reset_version = applied_reset_version

    def acknowledge_reset(self, version):
        with self._lock:
            self._applied_reset_version = max(self._applied_reset_version, version)

    # ---------- 状态 ----------

    @property
    def connected(self) -> bool:
        return time.time() - self.hello_ok_at < 6.0

    @property
    def vr_mode(self) -> bool:
        return self.connected and self.vr_overlay_enabled

    def snapshot(self) -> dict:
        with self._lock:
            fresh = time.time() - self.payload_at < 4.0
            payload = dict(self.payload) if fresh else {}
            if self._spatial_ocr_pending is not None:
                spatial = payload.get('spatial')
                payload['spatial'] = dict(spatial if isinstance(spatial, dict) else {},
                                          ocr_provider=self._spatial_ocr_pending)
            if self._cursor_edits:
                own = dict(payload.get('self') or {})
                text = own.get('pending') or ''
                for body in self._cursor_edits:
                    text, cursor = edit_source(text, body['op'], body.get('text', ''), body.get('count', 1),
                                               body.get('cursor'))
                own.update(pending=text, cursor=cursor, pending_manual=True, pending_correction={},
                           pending_editing=True)
                payload['self'] = own
            return payload

    def set_toast(self, text: str) -> None:
        with self._lock:
            self.toast = text
            self.toast_at = time.time()
            self.version += 1

    def current_toast(self, ttl: float = 5.0) -> str:
        with self._lock:
            return self.toast if self.toast and time.time() - self.toast_at < ttl else ''

    # ---------- 线程 ----------

    def _recv_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                # Windows 上对端端口不可达会在这里报 10054，忽略继续收
                if self._stop.is_set():
                    return
                continue
            try:
                payload = json.loads(data.decode('utf-8'))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            self._complete_pending_payload(payload)
            self._receive_payload(payload)

    def _receive_payload(self, payload):
        commands = payload.pop('commands', None)
        generation = reset_version(payload.pop(OVERLAY_RESET_VERSION, 0))
        action_at = payload.pop('self_action_at', 0)
        with self._lock:
            if action_at < self._self_action_at or self._inflight_cursor_edit is not None:
                current = self.payload.get('self') or {}
                own = {k: v for k, v in (payload.get('self') or {}).items() if k not in _DRAFT_FIELDS}
                own.update({key: current[key] for key in _DRAFT_FIELDS if key in current})
                payload['self'] = own
            else:
                self._self_action_at = action_at
            changed = payload != self.payload
            self.payload = payload
            self.payload_at = time.time()
            provider = spatial_ocr_provider(payload)
            if provider is not None:
                self.last_spatial_ocr_provider = provider
            if payload.get('display_mode'):
                self.display_mode = payload['display_mode']
            if self._update_vr_enabled(payload) or changed:
                self.version += 1
        self._take_commands(commands, generation)

    def _update_vr_enabled(self, data):
        """Called with _lock held. A late UDP packet can predate the latest hello."""
        enabled = data.get('vr_overlay_enabled')
        if type(enabled) is not bool:
            return False
        applied_at = data.get('config_applied_at_ms')
        if type(applied_at) is int and applied_at > 0:
            if applied_at < self._vr_enabled_at:
                return False
            self._vr_enabled_at = applied_at
        changed = enabled != self.vr_overlay_enabled
        self.vr_overlay_enabled = enabled
        return changed

    def _complete_pending_payload(self, payload):
        own = payload.get('self') or {}
        if not (own.get('pending_http') or own.get('dictation_preview_http')):
            return
        keys = ('pending_id', 'pending_revision', 'confirm_status')
        version = tuple(own.get(key) for key in keys)
        ok, response = self.request('/api/subtitles', timeout=0.8)
        full = response.get('self') or {}
        if not ok:
            return
        if own.get('dictation_preview_http') and own.get('dictation_status') == full.get('dictation_status'):
            own['dictation_preview'] = full.get('dictation_preview') or ''
            own.pop('dictation_preview_http', None)
        if own.get('pending_http') and full.get('pending') and version == tuple(full.get(key) for key in keys):
            own.update(pending=full['pending'], pending_correction=full.get('pending_correction') or {})
            own.pop('pending_http', None)

    def _take_commands(self, commands, generation=0) -> None:
        with self._lock:
            current = getattr(self, '_reset_version', 0)
            if generation < current:
                return
            if generation > current:
                self._reset_version = generation
                self._command_seq = 0
                self._commands = [{'kind': 'reset_overlay_position', OVERLAY_RESET_VERSION: generation}]
            if not isinstance(commands, list):
                return
            for command in commands:
                if not isinstance(command, dict):
                    continue
                try:
                    seq = int(command.get('seq') or 0)
                except (TypeError, ValueError):
                    continue
                if seq > self._command_seq:
                    self._command_seq = seq
                    self._commands.append(dict(command, overlay_reset_version=generation))

    def pop_commands(self) -> list:
        with self._lock:
            commands, self._commands = self._commands, []
        return commands

    def _hello_loop(self) -> None:
        while not self._stop.is_set():
            was_connected, was_mode = self.connected, self.display_mode
            with self._lock:
                body = {
                    'version': APP_VERSION, 'udp_port': self.udp_port, 'ready': self._ready,
                    APPLIED_RESET_VERSION: self._applied_reset_version,
                }
            ok, data = self.request('/api/vr/hello', body, timeout=2.0)
            with self._lock:
                enabled_changed = False
                if ok:
                    self.hello_ok_at = time.time()
                    self.display_mode = data.get('display_mode') or 'desktop'
                    enabled_changed = self._update_vr_enabled(data)
                if enabled_changed or was_connected != self.connected or was_mode != self.display_mode:
                    self.version += 1
            if ok:
                self._take_commands(None, reset_version(data.get(OVERLAY_RESET_VERSION)))
            self._stop.wait(2.0)

    def _self_action_loop(self) -> None:
        self._action_loop(self._self_actions, timeout=4.0)

    def _action_loop(self, actions=None, *, timeout=90.0) -> None:
        if actions is None:
            actions = self._actions
        while not self._stop.is_set():
            try:
                key, path, body = actions.get(timeout=0.5)
            except queue.Empty:
                continue
            if actions is self._self_actions and body is None:
                with self._lock:
                    own = self.payload.get('self') or {}
                    pending_id, revision = own.get('pending_id'), own.get('pending_revision')
                if not pending_id or not revision:
                    continue
                body = {'pending_id': pending_id, 'revision': revision}
                if path == '/api/self-correction/undo':
                    body['target'] = 'pending'
            request_timeout = 12.0 if path.startswith('/api/self-dictation/') else timeout
            with self._lock:
                if any(edit is body for edit in self._cursor_edits):
                    self._inflight_cursor_edit = body
            ok, data = self.request(path, body, timeout=request_timeout)
            message = str(data.get('message') or data.get('error') or '')
            if not ok:
                if actions is self._self_actions:
                    message = {
                        'stale': 'i18n:confirm.stale',
                        'unsupported': 'i18n:confirm.unsupported',
                    }.get(message, message if message.startswith('i18n:') else 'i18n:confirm.error')
                # 主程序返回的原因原样显示；没有原因时用界面语言的通用提示
                self.set_toast(message or 'i18n:toast.failed')
            with self._lock:
                if self._inflight_cursor_edit is body and body is not None:
                    self._inflight_cursor_edit = None
                    self._cursor_edits = [edit for edit in self._cursor_edits if edit is not body]
                    self.version += 1
                fields = data.get('self') if ok and actions is self._self_actions else None
                if key == 'spatial-ocr-provider':
                    provider = data.get('ocr_provider', body['ocr_provider'])
                    if ok and provider in ('local', 'cloud'):
                        self.last_spatial_ocr_provider = provider
                        spatial = self.payload.get('spatial')
                        self.payload['spatial'] = dict(spatial if isinstance(spatial, dict) else {}, ocr_provider=provider)
                    self._spatial_ocr_pending = None
                if ok:
                    self._echo_setting(key, body, data)
                action_at = data.get('self_action_at')
                if isinstance(fields, dict) and (action_at is None or action_at > self._self_action_at):
                    if action_at is not None:
                        self._self_action_at = action_at
                    own = {**(self.payload.get('self') or {}), **fields}
                    if 'cursor' in data:
                        own['cursor'] = data['cursor']
                    own.pop('pending_http', None)
                    self.payload['self'] = own
                    if self.connected:
                        self.payload_at = time.time()
                    self.version += 1
                if key is not None:
                    self.busy.discard(key)
                    self.version += 1

    def _echo_setting(self, key, body, response):
        """Refresh confirmed settings as soon as the HTTP reply arrives."""
        if key is None:
            return
        if key.startswith('toggles:'):
            self.payload['toggles'] = {**(self.payload.get('toggles') or {}), **body}
        elif key == 'mic-sync':
            self.payload['sync_vrc_mic_state'] = response.get('sync_vrc_mic_state', body['sync_vrc_mic_state'])
        elif key == 'self-confirm-mode':
            self.payload['self_confirm_mode'] = response.get('self_confirm_mode', body['enabled'])
        elif key == 'reverse-translation-mode':
            self.payload['reverse_translation_enabled'] = response.get('enabled', body['enabled'])
        elif key.startswith('lang:'):
            mode = key.split(':', 1)[1]
            self.payload[mode] = dict(self.payload.get(mode) or {},
                                      target_language=response.get('target_language', body['target_language']))

    # ---------- HTTP ----------

    def request(self, path: str, body: Optional[dict] = None, timeout: float = 5.0):
        return request_json(self.base_url, path, body, timeout)

    def submit(self, key: str, path: str, body: dict, *, fast=False) -> None:
        """排队执行一个 HTTP 操作；同一个 key 正在执行时忽略重复点击。"""
        with self._lock:
            if key in self.busy:
                return
            self.busy.add(key)
            if key == 'spatial-ocr-provider':
                self._spatial_ocr_pending = body['ocr_provider']
            self.version += 1
        (self._self_actions if fast else self._actions).put((key, path, body))

    def self_confirm_mode(self, enabled):
        self.submit('self-confirm-mode', '/api/self-confirm/mode', {'enabled': enabled}, fast=True)

    def reverse_translation_mode(self, enabled):
        self.submit('reverse-translation-mode', '/api/reverse-translation/mode', {'enabled': enabled}, fast=True)

    def set_toggles(self, /, **toggles) -> None:
        if toggles:
            self.submit('toggles:' + ','.join(sorted(toggles)), '/api/toggles', toggles)

    def set_sync_vrc_mic(self, enabled: bool) -> None:
        self.submit('mic-sync', '/api/vrchat/mic-setting', {'sync_vrc_mic_state': bool(enabled)})

    def self_confirm_action(self, action, pending_id, revision):
        body = {'pending_id': pending_id, 'revision': revision}
        if action == 'undo':
            path = '/api/self-correction/undo'
            body['target'] = 'pending'
        else:
            path = f'/api/self-confirm/{action}'
        self.submit(f'self-confirm:{action}', path, body, fast=True)

    def self_confirm_edit(self, op, *, text='', count=1, cursor=None, pending_id=None, revision=None):
        body = {'op': op}
        if op in ('append', 'insert', 'replace'):
            body['text'] = text
        elif op == 'backspace':
            body['count'] = count
        if cursor is not None:
            body['cursor'] = cursor
        if pending_id is not None or revision is not None:
            body.update(pending_id=pending_id, revision=revision)
        with self._lock:
            if op == 'insert' or (op in ('append', 'backspace') and cursor is not None):
                self._cursor_edits.append(body)
                self.version += 1
            self._self_actions.put((None, '/api/self-confirm/edit', body))

    def self_dictation(self, action='toggle'):
        self.submit('self-dictation', f'/api/self-dictation/{action}', {}, fast=True)

    def self_confirm_keyboard_action(self, action):
        if action not in ('confirm', 'clear', 'undo'):
            raise ValueError('Unknown keyboard draft action')
        path = '/api/self-correction/undo' if action == 'undo' else f'/api/self-confirm/{action}'
        self._self_actions.put((None, path, None))

    def self_confirm_send_latest(self):
        self.self_confirm_keyboard_action('confirm')

    # 便捷操作
    def start_modes(self, modes) -> None:
        self.submit('modes:' + ','.join(modes) + ':start', '/api/modes/start',
                    {'modes': list(modes), 'api_keys': {}})

    def stop_modes(self, modes) -> None:
        self.submit('modes:' + ','.join(modes) + ':stop', '/api/modes/stop', {'modes': list(modes)})

    def set_language(self, mode: str, lang: str) -> None:
        path = {
            'self': '/api/target-language',
            'others': '/api/others-target-language',
            'spatial': '/api/spatial-target-language',
        }[mode]
        self.submit(f'lang:{mode}', path, {'target_language': lang})


    def set_spatial_ocr_provider(self, provider) -> None:
        self.submit('spatial-ocr-provider', '/api/spatial-ocr-provider', {'ocr_provider': provider}, fast=True)

    def spatial_translate(self, capture_id, payload, callback) -> None:
        self._spatial.spatial_translate(capture_id, payload, callback)
