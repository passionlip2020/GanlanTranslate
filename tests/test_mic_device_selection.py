"""Tests for choosing the self-mode microphone from the web page.

The page must offer the same endpoint IDs that audio_capture records from
(config.MIC_DEVICE_ID). It used to send PyAudio indices instead, which the
WASAPI backend refuses, so self mode silently recorded nothing.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import nullcontext
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='WASAPI is Windows only')

import audio_capture  # noqa: E402
import audio_devices as audio_devices_module  # noqa: E402
import config  # noqa: E402
from wasapi_microphones import PREFIX, WasapiAudioDevices  # noqa: E402

TX = SimpleNamespace(id='{0.0.1.00000000}.{tx}', name='麦克风 (TX 301)', channels=1)
PICO = SimpleNamespace(id='{0.0.1.00000000}.{pico}', name='麦克风 (PicoStreamingMicrophone)', channels=2)


class FakeSoundcard:
    def __init__(self, microphones, default):
        self.microphones = microphones
        self.default = default

    def all_microphones(self, include_loopback=False):
        return list(self.microphones)

    def default_microphone(self):
        return self.default


def fake_devices(microphones, default):
    soundcard = FakeSoundcard(microphones, default)
    return WasapiAudioDevices(backend=lambda: soundcard, apartment=nullcontext)


@pytest.fixture
def mic_config(monkeypatch):
    monkeypatch.setattr(config, 'MIC_DEVICE_ID', None)
    monkeypatch.setattr(config, 'MIC_DEVICE_INDEX', None)


def test_input_devices_endpoint_offers_recording_ids(monkeypatch, mic_config):
    from ui import app as ui_app

    monkeypatch.setattr(audio_devices_module, 'audio_devices', fake_devices([TX, PICO], TX))
    config.MIC_DEVICE_ID = PREFIX + PICO.id

    response = ui_app.app.test_client().get('/api/audio/input-devices')

    assert response.status_code == 200
    data = response.get_json()
    assert [d['id'] for d in data['devices']] == [PREFIX + TX.id, PREFIX + PICO.id]
    assert [d['name'] for d in data['devices']] == [TX.name, PICO.name]
    assert data['default_id'] == PREFIX + TX.id
    assert data['default_name'] == TX.name
    assert data['selected_id'] == PREFIX + PICO.id
    assert data['follows_default'] is True


def test_concurrent_device_enumeration_reuses_snapshot_and_current_selection(monkeypatch, mic_config):
    from concurrent.futures import ThreadPoolExecutor
    from ui import app as web

    started, release = Event(), Event()
    devices = fake_devices([TX, PICO], TX)
    enumerate_devices = devices.list_inputs

    def slow_devices():
        started.set()
        assert release.wait(4)
        return enumerate_devices()

    devices.list_inputs = Mock(side_effect=slow_devices)
    monkeypatch.setattr(audio_devices_module, 'audio_devices', devices)
    monkeypatch.setattr(web, '_input_devices_probe', web._ProbeSnapshot(1))
    request = lambda: web.app.test_client().get('/api/audio/input-devices')
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(request)
        try:
            assert started.wait(2)
            follower = pool.submit(request).result(2)
            assert follower.status_code == 202 and follower.json['pending']
        finally:
            release.set()
        first = leader.result(2)
        assert first.status_code == 200
        config.MIC_DEVICE_ID = PREFIX + PICO.id
        latest = request().json
        assert latest['selected_id'] == config.MIC_DEVICE_ID
        assert latest['devices'] == first.json['devices']
        devices.list_inputs.assert_called_once()


def test_same_name_devices_get_different_suffixes(monkeypatch, mic_config):
    from ui import app as ui_app

    first = SimpleNamespace(id='{a}', name='USB Mic', channels=1)
    second = SimpleNamespace(id='{b}', name='USB Mic', channels=1)
    monkeypatch.setattr(audio_devices_module, 'audio_devices', fake_devices([first, second], first))

    devices = ui_app.app.test_client().get('/api/audio/input-devices').get_json()['devices']

    suffixes = [d['label_suffix'] for d in devices]
    assert all(suffixes) and suffixes[0] != suffixes[1]


def test_web_selection_sets_recording_device(mic_config):
    from ui import app as ui_app

    config.MIC_DEVICE_INDEX = 25
    success, _message_id, _message = ui_app.update_config(
        {'mic_control': {'mic_device_id': PREFIX + PICO.id}}
    )

    assert success is True
    assert config.MIC_DEVICE_ID == PREFIX + PICO.id
    assert config.MIC_DEVICE_INDEX is None
    mic = ui_app.app.test_client().get('/api/config').get_json()['mic_control']
    assert mic['mic_device_id'] == PREFIX + PICO.id

    ui_app.update_config({'mic_control': {'mic_device_id': None}})
    assert config.MIC_DEVICE_ID is None


def test_legacy_index_falls_back_to_system_default(mic_config, capsys):
    from ui import app as ui_app

    config.MIC_DEVICE_ID = PREFIX + PICO.id
    success, _message_id, _message = ui_app.update_config({'mic_control': {'mic_device_index': 25}})

    assert success is True
    assert config.MIC_DEVICE_ID is None
    assert config.MIC_DEVICE_INDEX is None
    assert '旧版麦克风序号' in capsys.readouterr().out


def _capture_state(capture_device_id):
    return SimpleNamespace(
        audio_executor=None,
        stream=object(),
        capture_device_id=capture_device_id,
        mic=None,
    )


def _run_maintain(monkeypatch, devices, state):
    calls = []

    async def fake_close(s):
        calls.append('close')

    async def fake_init(s, selection):
        calls.append('init')
        s.capture_device_id = devices.resolve(*selection)

    monkeypatch.setattr(audio_capture, 'audio_devices', devices)
    monkeypatch.setattr(audio_capture, 'close_audio_stream', fake_close)
    monkeypatch.setattr(audio_capture, 'init_audio_stream', fake_init)
    ready = asyncio.run(audio_capture.maintain_audio_source(state))
    return ready, calls


def test_capture_keeps_running_on_system_default(monkeypatch, mic_config):
    devices = fake_devices([TX, PICO], TX)
    state = _capture_state(PREFIX + TX.id)

    ready, calls = _run_maintain(monkeypatch, devices, state)

    assert ready is True
    assert calls == []


def test_capture_switches_to_the_selected_microphone(monkeypatch, mic_config):
    devices = fake_devices([TX, PICO], TX)
    state = _capture_state(PREFIX + TX.id)
    config.MIC_DEVICE_ID = PREFIX + PICO.id

    ready, calls = _run_maintain(monkeypatch, devices, state)

    assert ready is True
    assert calls == ['close', 'init']
    assert state.capture_device_id == PREFIX + PICO.id


def test_unavailable_microphone_is_reported_in_the_web_log(monkeypatch, mic_config, capsys):
    devices = fake_devices([TX], TX)
    state = _capture_state(PREFIX + TX.id)
    config.MIC_DEVICE_ID = PREFIX + PICO.id

    ready, _calls = _run_maintain(monkeypatch, devices, state)

    assert ready is False
    assert '[Audio] 麦克风暂不可用' in capsys.readouterr().out


@pytest.mark.parametrize('resume_in_flight', [False, True])
def test_capture_switch_resets_dsp_and_syncs_dashscope(monkeypatch, mic_config, resume_in_flight):
    from app_state import AppState
    from audio_runtime_guard import MicrophoneSelectionError

    native_rates = {'old': 32000, 'new': 48000}
    available = {'old'}
    resolves = []
    audio_threads = set()
    asr_threads = set()
    events = []
    sent = []
    paused = Event()
    resume_entered = Event()
    release_resume = Event()
    old_first = b'\x01\x00' * 512
    old_held = b'\x02\x00' * 528
    new_speech = b'\x03\x00' * 512
    silence = b'\x00\x00' * 512
    streams = {token: Mock(name=token) for token in native_rates}

    def resolve(token, _index):
        audio_threads.add(get_ident())
        resolves.append(token)
        if token not in available:
            raise MicrophoneSelectionError('unplugged')
        return token

    def acquire(token, _index):
        audio_threads.add(get_ident())
        session = SimpleNamespace(
            device_id=token,
            get_device_info_by_index=lambda _: {
                'defaultSampleRate': native_rates[token],
                'prefer_native_rate': True,
                'maxInputChannels': 1 if token == 'old' else 2,
                'capture_all_channels': True,
            },
            open=Mock(return_value=streams[token]),
        )
        streams[token].close.side_effect = lambda: audio_threads.add(get_ident())
        return session, 0

    def pause():
        asr_threads.add(get_ident())
        events.append('pause')
        paused.set()

    def resume():
        asr_threads.add(get_ident())
        events.append('resume')
        resume_entered.set()
        if resume_in_flight:
            assert release_resume.wait(2)
        paused.clear()

    def send(frame):
        asr_threads.add(get_ident())
        sent.append((frame, paused.is_set()))

    monkeypatch.setattr(audio_capture, 'audio_devices', SimpleNamespace(
        resolve=resolve, acquire=acquire, release=Mock(), supports_hotplug=True,
    ))
    resampler = Mock(side_effect=lambda rate, *_args, **_kwargs: SimpleNamespace(rate=rate))
    processor = Mock(side_effect=lambda **_kwargs: object())
    monkeypatch.setattr(audio_capture, 'AudioResampler', resampler)
    monkeypatch.setattr(audio_capture, 'MicrophoneAudioProcessor', processor)
    monkeypatch.setattr(audio_capture, 'MIC_DEVICE_RETRY_SECONDS', 0.25)
    monkeypatch.setattr(config, 'SAMPLE_RATE', 16000)
    config.MIC_DEVICE_ID = 'old'

    async def wait_for(check):
        async def poll():
            while not check():
                await asyncio.sleep(0.001)
        await asyncio.wait_for(poll(), timeout=3)

    async def run():
        state = AppState()
        state.stop_event = asyncio.Event()
        state.self_enabled = state.recognition_active = True
        state.current_asr_backend = 'qwen_audio3'
        state.recognition_instance = SimpleNamespace(pause=pause, resume=resume, send_audio_frame=send)
        state.vad_enabled = True
        vad = state.vad_processor = Mock(is_speaking=False, last_confidence=1.0, _silence_counter=0)
        vad.process_chunk.side_effect = lambda samples: setattr(vad, 'is_speaking', bool(samples[0]))
        vad.reset.side_effect = lambda: setattr(vad, 'is_speaking', False)
        old_frames = iter([old_first, silence] + ([old_held] if resume_in_flight else []))
        new_reads = []

        async def read(s):
            if s.stream is streams['old']:
                frame = next(old_frames, b'')
                if frame == silence:
                    await wait_for(lambda: bool(sent))
                elif frame == old_held:
                    await wait_for(paused.is_set)
                return frame
            if not new_reads:
                new_reads.append((s._vad_pending_samples, s._vad_was_speaking))
                return new_speech
            return b''

        monkeypatch.setattr(audio_capture, 'read_audio_data', read)
        assert await audio_capture.maintain_audio_source(state)
        old_resampler, old_processor = state.resampler, state.audio_processor
        generation = state.audio_send_generation
        capture = asyncio.create_task(audio_capture.audio_capture_task(state))
        try:
            await wait_for(resume_entered.is_set if resume_in_flight else paused.is_set)
            config.MIC_DEVICE_ID = 'new'
            state.mic_device_changed.set()
            await wait_for(lambda: 'new' in resolves)
            release_resume.set()
            await wait_for(lambda: state.stream is None)
            assert config.MIC_DEVICE_ID == 'new'
            assert state.audio_send_generation == generation + 1
            assert state.resampler is None and state.audio_processor is None
            assert resolves.count('new') == 1
            await asyncio.sleep(0.03)
            assert resolves.count('new') == 1

            available.add('new')
            await wait_for(lambda: any(frame == new_speech for frame, _ in sent))
            assert sent == [(old_first, False), (new_speech, False)]
            assert events == ['pause', 'resume']
            assert new_reads == [(None, False)]
            vad.reset.assert_called_once()
            assert state.resampler is not old_resampler and state.resampler.rate == 48000
            assert state.audio_processor is not old_processor
            assert state.input_sample_rate == 48000 and state.capture_channels == 2
            streams['old'].close.assert_called_once()
            assert len(audio_threads) == len(asr_threads) == 1
            assert audio_threads.isdisjoint(asr_threads)
        finally:
            release_resume.set()
            state.stop_event.set()
            state.mic_device_changed.set()
            await asyncio.wait_for(capture, timeout=3)
            await audio_capture.close_audio_stream(state)
            for executor in (state.audio_executor, state.asr_send_executor, state.others_asr_executor, state.executor):
                executor.shutdown()

    asyncio.run(run())


def test_read_failure_drops_queued_audio_before_reopening(monkeypatch, mic_config):
    from app_state import AppState

    async def run():
        state = AppState()
        state.stop_event = asyncio.Event()
        state.self_enabled = state.recognition_active = True
        state.current_asr_backend = 'local'
        state.vad_enabled = False
        state._audio_hotplug_enabled = False
        state._audio_selection = (None, None)
        old_stream = state.stream = object()
        loop = asyncio.get_running_loop()
        sending, closed, fresh_sent = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release_send = Event()
        sent = []
        old_frames = iter([b'first', b'stale', None])
        new_frames = iter([b'fresh'])

        def send(frame):
            sent.append(frame)
            if frame == b'first':
                loop.call_soon_threadsafe(sending.set)
                release_send.wait(3)
            if frame == b'fresh':
                loop.call_soon_threadsafe(fresh_sent.set)

        async def read(s):
            if s.stream is old_stream:
                frame = next(old_frames)
                if frame == b'stale':
                    await sending.wait()
                return frame
            return next(new_frames, b'')

        async def close(s):
            s.stream = None
            closed.set()

        async def open_stream(s, _selection):
            s.stream = object()

        state.recognition_instance = SimpleNamespace(send_audio_frame=send)
        monkeypatch.setattr(audio_capture, 'read_audio_data', read)
        monkeypatch.setattr(audio_capture, 'close_audio_stream', close)
        monkeypatch.setattr(audio_capture, 'init_audio_stream', open_stream)
        monkeypatch.setattr(audio_capture, 'audio_devices', SimpleNamespace(resolve=lambda *_: None))
        monkeypatch.setattr(audio_capture, 'MIC_DEVICE_RETRY_SECONDS', 0.01)
        capture = asyncio.create_task(audio_capture.audio_capture_task(state))
        try:
            await asyncio.wait_for(closed.wait(), timeout=3)
            assert state.audio_send_generation == 1
            release_send.set()
            await asyncio.wait_for(fresh_sent.wait(), timeout=3)
            assert sent == [b'first', b'fresh']
        finally:
            release_send.set()
            state.stop_event.set()
            state.mic_device_changed.set()
            await asyncio.wait_for(capture, timeout=3)
            for executor in (state.audio_executor, state.asr_send_executor, state.others_asr_executor, state.executor):
                executor.shutdown()

    asyncio.run(run())
