"""Shutdown, single-flight probe and bounded audio backlog regressions."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_proctap_start_failure_retries_cleanup_before_replacing_tap(monkeypatch):
    from process_audio_capture import ProcessLoopbackCapture

    first, second = Mock(), Mock()
    first.start.side_effect = RuntimeError('start failed after allocating')
    first.stop.side_effect = [RuntimeError('busy'), RuntimeError('still busy'), None]
    factory = Mock(side_effect=[first, second])
    monkeypatch.setitem(sys.modules, 'proctap', SimpleNamespace(ProcessAudioCapture=factory))
    capture = ProcessLoopbackCapture(target_sample_rate=48000)

    with pytest.raises(RuntimeError, match='start failed'):
        capture.start(10)
    assert capture._tap is first and not capture.active
    first.stop.assert_called_once()
    with pytest.raises(RuntimeError, match='still busy'):
        capture.start(20)
    factory.assert_called_once()
    assert capture._tap is first

    capture.start(20)
    assert capture.active and capture._tap is second
    assert first.stop.call_count == 3
    capture.stop()
    capture.stop()
    second.stop.assert_called_once()
    assert capture._tap is None and not capture.active


def test_proctap_retains_worker_when_dependency_drops_its_reference(monkeypatch):
    from process_audio_capture import ProcessLoopbackCapture

    worker = Mock(spec=threading.Thread, ident=1)
    worker.is_alive.side_effect = [True, False]
    tap = Mock(_thread=worker)
    tap.stop.side_effect = lambda: setattr(tap, '_thread', None)
    monkeypatch.setitem(sys.modules, 'proctap', SimpleNamespace(ProcessAudioCapture=Mock(return_value=tap)))
    capture = ProcessLoopbackCapture(target_sample_rate=48000)
    capture.start(10)
    with pytest.raises(RuntimeError, match='ProcTap'):
        capture.stop()
    assert capture._tap is tap and capture._tap_worker is worker
    capture.stop()
    assert capture._tap is None and capture._tap_worker is None
    assert worker.join.call_count == 2


def test_others_final_consumer_bounds_backlog_and_is_awaited_on_exit(monkeypatch):
    from others_pipeline import OthersRecognitionCallback, _MAX_PENDING_FINALS

    async def check():
        state = SimpleNamespace(others_audio_generation=1, others_enabled=True)
        callback = OthersRecognitionCallback(state, Mock())
        callback.loop = asyncio.get_running_loop()
        started, finish, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        handled = []

        async def handle(text, _audio, _generation):
            handled.append(text)
            if text == 'first':
                started.set()
                await finish.wait()
            elif text == 'last':
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        monkeypatch.setattr(callback, '_handle_final', handle)
        callback._enqueue_final('first', None, 1)
        await asyncio.wait_for(started.wait(), 1)
        count = _MAX_PENDING_FINALS * 3

        def feed():
            for index in range(count):
                callback._enqueue_final(index, None, 1)
            callback._enqueue_final('last', None, 1)

        await asyncio.to_thread(feed)
        assert len(callback._pending_finals) == _MAX_PENDING_FINALS
        consumer = callback._final_consumer
        finish.set()
        await asyncio.sleep(0)
        assert handled == ['first', *range(count - _MAX_PENDING_FINALS + 1, count), 'last']
        await callback.close()
        assert consumer.done() and cancelled.is_set()
        callback._enqueue_final('late', None, 1)
        assert callback._final_consumer is None and not callback._pending_finals

    asyncio.run(check())


def test_local_asr_bounds_waiting_finals_by_duration_and_count(monkeypatch):
    from speech_recognizers import local_speech_recognizer as local

    monkeypatch.setattr(local.LocalSpeechRecognizer, '_create_vad', Mock())
    recognizer = local.LocalSpeechRecognizer(Mock())
    recognizer._active_transcribe_future = Future()
    try:
        second = local.LOCAL_VAD_SAMPLE_RATE
        for _ in range(12):
            recognizer._enqueue_transcribe(np.ones(20 * second, dtype=np.float32), is_final=True)
        queued = recognizer._waiting_final_audio
        assert sum(clip.size for clip in queued) == local._MAX_WAITING_FINAL_SECONDS * second
        for index in range(20):
            recognizer._enqueue_transcribe(np.full(32, index, dtype=np.float32), is_final=True)
        assert len(queued) == local._MAX_WAITING_FINALS
        assert [clip[0] for clip in queued] == list(range(20 - local._MAX_WAITING_FINALS, 20))
    finally:
        recognizer._asr_executor.shutdown(wait=True)


def test_qwen_does_not_restart_heartbeat_until_old_thread_has_exited(monkeypatch):
    from speech_recognizers import qwen_speech_recognizer as qwen

    recognizer = qwen.QwenSpeechRecognizer(Mock())
    old, new = Mock(), Mock()
    entered, release, new_started = threading.Event(), threading.Event(), threading.Event()
    stopped = []

    def worker(conversation, stop):
        stopped.append(stop)
        if conversation is old:
            entered.set()
            release.wait(5)
        else:
            new_started.set()
            stop.wait(5)

    monkeypatch.setattr(qwen, 'OmniRealtimeConversation', Mock(side_effect=[old, new]))
    monkeypatch.setattr(qwen, 'refresh_system_proxy_env', Mock())
    monkeypatch.setattr(recognizer, '_keepalive_worker', worker)
    try:
        recognizer.start()
        assert entered.wait(2)
        old_worker = recognizer._keepalive_thread
        assert old_worker.is_alive()
        recognizer._adapter.on_close(1000, '')
        assert stopped[0].is_set()
        recognizer.start()
        assert recognizer._keepalive_thread is old_worker
        assert not new_started.is_set()
        release.set()
        old_worker.join(2)
        assert not old_worker.is_alive()
        recognizer.send_audio_frame(b'\x00\x00')
        assert new_started.wait(2)
        assert recognizer._keepalive_thread is not old_worker
        assert stopped[1] is not stopped[0] and not stopped[1].is_set()
    finally:
        release.set()
        recognizer.stop()
    assert recognizer._keepalive_thread is None


def test_qwen_expired_closing_conversation_detaches_and_closes(monkeypatch):
    from speech_recognizers import qwen_speech_recognizer as qwen

    monkeypatch.setattr(qwen, '_SESSION_FINISH_TIMEOUT', 0.02)
    recognizer = qwen.QwenSpeechRecognizer(Mock())
    closed = threading.Event()
    conversation = Mock(close=Mock(side_effect=closed.set))
    adapter = recognizer._adapter = recognizer._create_adapter()
    adapter.attach_conversation(conversation)
    recognizer._conversation = conversation
    recognizer.pause()
    assert closed.wait(2)
    assert not recognizer._closing_conversations and adapter._conversation is None
    adapter.on_event({'type': 'session.finished'})
    recognizer.stop()
    conversation.close.assert_called_once()


def test_vr_bridge_stop_joins_and_closes_its_socket(monkeypatch):
    import vr_bridge

    sockets = [Mock(), Mock()]
    send = threading.Event()
    sockets[0].sendto.side_effect = lambda *_: send.set()
    monkeypatch.setattr(vr_bridge, 'SEND_INTERVAL', 0.001)
    monkeypatch.setattr(vr_bridge.config, 'VR_OVERLAY_ENABLED', True)
    monkeypatch.setattr(vr_bridge, 'socket', SimpleNamespace(
        AF_INET=2, SOCK_DGRAM=2, socket=Mock(side_effect=sockets),
    ))
    bridge = vr_bridge.VRBridge(lambda: {'self': {}})
    try:
        bridge.start()
        assert send.wait(2)
        first = bridge._thread
        bridge.stop()
        assert not first.is_alive()
        sockets[0].close.assert_called_once()
        bridge.start()
        assert bridge._thread is not first
    finally:
        bridge.stop()
    assert bridge._thread is None and bridge._sock is None
    sockets[1].close.assert_called_once()


def test_vrchat_detector_closes_zeroconf_on_start_failure_and_exit(monkeypatch):
    import zeroconf
    from vrchat_detector import _VRChatOSCQueryLocator

    first, second = Mock(), Mock()
    second.get_service_info.return_value = SimpleNamespace(port=9301)
    browser = Mock()
    browser.cancel.side_effect = RuntimeError('cancel failed')
    monkeypatch.setattr(zeroconf, 'Zeroconf', Mock(side_effect=[first, second]))
    monkeypatch.setattr(zeroconf, 'ServiceBrowser', Mock(side_effect=[RuntimeError('browser failed'), browser]))
    locator = _VRChatOSCQueryLocator()
    with pytest.raises(RuntimeError, match='browser failed'):
        locator.ports(0)
    first.close.assert_called_once()
    assert locator._zc is None and locator._browser is None
    assert locator.ports(0) == []
    service = 'VRChat-Client-1234._oscjson._tcp.local.'
    locator.add_service(second, '_oscjson._tcp.local.', service)
    assert locator.ports(0) == [9301]
    locator.close()
    locator.add_service(second, '_oscjson._tcp.local.', service)
    assert not locator._ports
    browser.cancel.assert_called_once()
    second.close.assert_called_once()


def test_vrchat_mic_endpoint_coalesces_concurrent_requests_and_reuses_sample(monkeypatch):
    import config
    import vrchat_detector
    from app_state import get_state, set_state
    from osc_manager import osc_manager
    from ui import app as web

    started, release = threading.Event(), threading.Event()
    status = {'is_running': True, 'should_translate': True}

    def probe(**_):
        started.set()
        assert release.wait(5)
        return SimpleNamespace(to_dict=lambda: status)

    detect = Mock(side_effect=probe)
    monkeypatch.setattr(vrchat_detector, 'get_mic_status', detect)
    monkeypatch.setattr(web, '_vrchat_mic_probe', web._ProbeSnapshot(3))
    monkeypatch.setattr(config, 'VRCHAT_MIC_USER_OPEN', None)
    monkeypatch.setattr(config, 'SYNC_VRC_MIC_STATE', True)
    previous = get_state()
    set_state(None)
    request = lambda: web.app.test_client().get('/api/vrchat-mic-status')
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            leader = pool.submit(request)
            try:
                assert started.wait(2)
                followers = list(pool.map(lambda _: request(), range(8), timeout=2))
                assert all(r.status_code == 202 and r.json['pending'] for r in followers)
                detect.assert_called_once()
            finally:
                release.set()
            first = leader.result(2)
            assert first.json['is_running']
            assert request().json['checked_at'] == first.json['checked_at']
            detect.assert_called_once()
        set_state(SimpleNamespace(
            vrchat_mic_snapshot=(None, osc_manager.last_mute_value, time.time(), {'is_running': False}),
            vrchat_mic_open=False,
        ))
        assert request().json['is_running'] is False
        detect.assert_called_once()
    finally:
        set_state(previous)


def test_service_loop_waits_for_default_executor_after_task_cancellation(monkeypatch):
    import main
    from ui import app as web

    started, release, cancelled = threading.Event(), threading.Event(), threading.Event()

    async def work():
        try:
            await asyncio.to_thread(lambda: (started.set(), release.wait(5)))
        finally:
            cancelled.set()

    async def service(**kwargs):
        asyncio.create_task(work())
        while not started.is_set():
            await asyncio.sleep(0.001)
        kwargs['lifecycle_callback']('stopped', False)

    monkeypatch.setattr(main, 'main', service)
    monkeypatch.setattr(web, 'service_status', {'lifecycle': 'running', 'running': True})
    monkeypatch.setattr(web, 'service_loop', None)
    monkeypatch.setattr(web, 'stop_event', None)
    thread = threading.Thread(target=web.run_service_async)
    thread.start()
    try:
        assert cancelled.wait(2)
        assert thread.is_alive()
        assert web._get_service_lifecycle() == 'stopping'
        assert not web.service_loop.is_closed()
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive()
    assert web._get_service_lifecycle() == 'stopped'
    assert web.service_loop is None


def test_mode_stop_timeout_keeps_mode_owned_until_cleanup_finishes():
    import main

    async def check():
        state = SimpleNamespace(mode_tasks={}, mode_status={'others': 'running'})
        started, drained = asyncio.Event(), asyncio.Event()

        async def mode():
            try:
                started.set()
                await asyncio.Future()
            finally:
                await drained.wait()

        task = state.mode_tasks['others'] = asyncio.create_task(mode())
        await started.wait()
        result = await main._stop_modes(state, ['others'], timeout=0.01)
        assert result['others'][0] is False
        assert state.mode_status['others'] == 'stopping'
        assert not task.done() and state.mode_tasks['others'] is task
        drained.set()
        result = await main._stop_modes(state, ['others'], timeout=None)
        assert result['others'][0] is True and task.cancelled()
        assert task.cancelling() == 1

    asyncio.run(check())

def test_toggles_during_start_apply_only_latest_values(monkeypatch):
    import config
    import main
    from app_state import AppState, get_state, set_state
    from ui import app as web

    started, allow_running, applied = threading.Event(), threading.Event(), threading.Event()
    calls = []
    prior = get_state()

    async def service(**kwargs):
        state = AppState()
        state.main_loop = asyncio.get_running_loop()
        state.stop_event = asyncio.Event()
        set_state(state)
        notify = kwargs['lifecycle_callback']
        notify('starting', False)
        started.set()
        try:
            await asyncio.to_thread(allow_running.wait, 5)
            notify('running', False)
            await state.stop_event.wait()
        finally:
            await asyncio.gather(*state.runtime_tasks, return_exceptions=True)
            for executor in (state.executor, state.audio_executor, state.asr_send_executor, state.others_asr_executor):
                executor.shutdown()

    async def apply(_state, toggles, **_):
        calls.append(toggles)
        applied.set()

    monkeypatch.setattr(main, 'main', service)
    monkeypatch.setattr(main, 'set_mode_toggles', apply)
    monkeypatch.setattr(web, '_startup_toggles_pending', False)
    monkeypatch.setattr(web, '_startup_keys_changed', False)
    monkeypatch.setattr(web, 'service_thread', None)
    monkeypatch.setattr(web, 'service_loop', None)
    monkeypatch.setattr(web, 'stop_event', None)
    monkeypatch.setattr(web, 'service_status', {'lifecycle': 'stopped', 'running': False})
    monkeypatch.setattr(config, 'SCREENSHOT_TRANSLATION_ENABLED', False)
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', 0)

    web._start_service_thread((), keep_service_warm=True)
    thread = web.service_thread
    try:
        assert started.wait(2)
        client = web.app.test_client()
        for enabled in (True, False, True):
            assert client.post('/api/toggles', json={'screenshot': enabled}).status_code == 200
        assert not calls and web._startup_toggles_pending
        allow_running.set()
        assert applied.wait(2)
        assert len(calls) == 1 and calls[0]['screenshot'] is True
    finally:
        allow_running.set()
        web._request_service_stop()
        thread.join(5)
        set_state(prior)
    assert not thread.is_alive()
