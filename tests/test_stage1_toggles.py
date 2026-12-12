"""Stage 1 service and API tests with fake audio, OSC and ASR."""

import asyncio
from contextlib import asynccontextmanager
from statistics import median
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

import config
import main
import others_pipeline
import process_audio_capture
import vrchat_detector
from app_state import get_state, set_state
from local_asr import model_manager, vad_processor
from presets import _migrate_values
from recognition_handler import is_effective_mic_control_enabled
from ui import app as web
from vr_overlay.settings import DEFAULTS


VOICE_MODES = {'self': 'running', 'others': 'running'}
ALL_ON = {'self': True, 'others': True, 'screenshot': True}
ALL_OFF = dict.fromkeys(ALL_ON, False)


async def eventually(check):
    async def wait():
        while not check():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(wait(), 3)


class FakeRecognizer:
    def __init__(self, callback):
        self.callback = callback
        self.start = Mock(side_effect=callback.on_session_started)
        self.resume = Mock()
        self.pause = Mock()
        self.stop = Mock(side_effect=callback.on_session_stopped)
        self.send_audio_frame = Mock()


@pytest.fixture
def runtime(monkeypatch):
    for mode, field in config.TRANSLATION_TOGGLE_FIELDS.items():
        monkeypatch.setattr(config, field, ALL_ON[mode])
    monkeypatch.setattr(config, 'SYNC_VRC_MIC_STATE', False)
    monkeypatch.setattr(config, 'ENABLE_MIC_CONTROL', False)
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    monkeypatch.setattr(config, 'TRANSLATION_API_TYPE', 'google_web')
    monkeypatch.setattr(config, 'DASHSCOPE_API_KEY', uuid4().hex)
    monkeypatch.setattr(config, 'LLM_API_KEY', '')
    monkeypatch.setattr(config, 'PREFERRED_ASR_BACKEND', 'local:sensevoice')
    monkeypatch.setattr(config, 'OTHERS_ASR_BACKEND', 'qwen')
    monkeypatch.setattr(config, 'CONFIG_APPLIED_AT_MS', 0)
    monkeypatch.setattr(config, 'MUTE_DELAY_SECONDS', 0)
    monkeypatch.setattr(config, 'VRCHAT_MIC_DETECTION_ENABLED', True)
    monkeypatch.setattr(config, 'VRCHAT_MIC_USER_OPEN', None)
    monkeypatch.setattr(config, 'IPC_ENABLED', True)
    monkeypatch.setattr(config, 'VAD_ENABLED', True)
    monkeypatch.setattr(config, 'SAMPLE_RATE', 16000)
    monkeypatch.setattr(web, 'service_status', {'lifecycle': 'stopped', 'running': False})
    monkeypatch.setattr(main, 'stop_event', None)
    monkeypatch.setattr(main, 'init_dashscope_api_key', Mock())
    monkeypatch.setattr(main, 'refresh_system_proxy_env', Mock(return_value={}))
    monkeypatch.setattr(main, '_create_language_detector', Mock(return_value=None))
    osc = Mock(start_server=AsyncMock(), stop_server=AsyncMock(), set_typing=AsyncMock(), last_mute_value=None)
    monkeypatch.setattr(main, 'osc_manager', osc)
    ipc = Mock(start=AsyncMock(), stop=AsyncMock())
    ipc_factory = Mock(return_value=ipc)
    monkeypatch.setattr(main, 'IPCClient', ipc_factory)
    mic = Mock(return_value=SimpleNamespace(should_translate=False, detail='muted or absent'))
    monkeypatch.setattr(main, '_get_vrchat_mic_status', mic)
    monkeypatch.setattr(vrchat_detector, 'get_mic_status', Mock(return_value=SimpleNamespace(
        to_dict=lambda: {'is_running': False, 'should_translate': False},
    )))

    def read(*args, **kwargs):
        sleep(0.004)
        return b'\x01\x00' * 512

    stream = Mock(read=Mock(side_effect=read))
    capture = Mock(active=True, read=Mock(side_effect=read))
    monkeypatch.setattr(process_audio_capture, 'ProcessLoopbackCapture', Mock(return_value=capture))
    monkeypatch.setattr(vrchat_detector, 'get_vrchat_pid', lambda: 42)

    def new_vad():
        return Mock(is_speaking=True, last_confidence=1.0, _silence_counter=0)

    self_vad = new_vad()
    others_vad = new_vad()
    monkeypatch.setattr(main, '_create_self_vad', Mock(return_value=self_vad))
    monkeypatch.setattr(vad_processor, 'VADProcessor', Mock(return_value=others_vad))
    monkeypatch.setattr(model_manager, 'is_silero_cached', lambda: True)
    monkeypatch.setattr(main, '_load_self_hot_words', Mock(return_value=(None, None, None)))
    monkeypatch.setattr(others_pipeline, '_load_others_asr_vocab', Mock(return_value=(None, None, None)))
    monkeypatch.setattr(main, 'validate_asr_model', Mock())
    monkeypatch.setattr(others_pipeline, 'validate_asr_model', Mock())
    build_self = Mock(side_effect=lambda **kw: FakeRecognizer(kw['callback']))
    build_others = Mock(side_effect=lambda **kw: FakeRecognizer(kw['callback']))
    monkeypatch.setattr(main, 'create_recognizer', build_self)
    monkeypatch.setattr(others_pipeline, 'create_recognizer', build_others)

    async def init_audio(state):
        state.stream = stream
        state.input_block_size = 512
        state._audio_selection = (config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX)
        state._audio_hotplug_enabled = False
        return True

    init = AsyncMock(side_effect=init_audio)
    close = AsyncMock()
    monkeypatch.setattr(main, 'maintain_audio_source', init)
    monkeypatch.setattr(main, 'close_audio_stream', close)
    translator = SimpleNamespace(clear_contexts=Mock())

    def initialize_translator(state, cfg):
        state.translator = translator
        state.translation_api_type = cfg.translation_api_type
        state.target_language = cfg.target_language

    build_translator = Mock(side_effect=initialize_translator)
    monkeypatch.setattr(main, 'reinitialize_translator', build_translator)
    monkeypatch.setattr(main, 'reinitialize_translator_compat', Mock())

    @asynccontextmanager
    async def service(*, warm=True, initial_modes=None):
        previous = get_state()
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(web, 'service_loop', loop)

        def lifecycle(value, active):
            web._set_service_status(lifecycle=value, recognition_active=active)

        task = asyncio.create_task(main.main(
            lifecycle_callback=lifecycle, initial_modes=initial_modes, keep_alive_when_all_stopped=warm,
        ))
        try:
            await eventually(lambda: web._get_service_lifecycle() == 'running' or task.done())
            if task.done():
                task.result()
            yield get_state(), task
        finally:
            current = get_state()
            if current is not previous:
                current.stop_event.set()
            try:
                await asyncio.wait_for(task, 5)
            finally:
                set_state(previous)

    client = web.app.test_client()

    async def request(method, path, payload=None):
        return await asyncio.to_thread(client.open, path, method=method, json=payload)

    return SimpleNamespace(
        service=service, request=request, osc=osc, ipc=ipc, ipc_factory=ipc_factory,
        mic=mic, stream=stream, capture=capture, init=init, close=close,
        self_vad=self_vad, others_vad=others_vad, build_self=build_self,
        build_others=build_others, build_translator=build_translator,
    )


def test_stage1_defaults_and_legacy_preset_alias():
    assert all(getattr(config, field) is True for field in config.TRANSLATION_TOGGLE_FIELDS.values())
    assert DEFAULTS['spatial_enabled'] is True
    assert config.SYNC_VRC_MIC_STATE is config.ENABLE_MIC_CONTROL is False
    assert not is_effective_mic_control_enabled('qwen')
    assert not is_effective_mic_control_enabled('local')
    assert config.get_default_ui_config()['toggles'] == ALL_ON
    assert _migrate_values({'ENABLE_MIC_CONTROL': True}) == {'SYNC_VRC_MIC_STATE': True}
    assert _migrate_values({'ENABLE_MIC_CONTROL': True, 'SYNC_VRC_MIC_STATE': False}) == {
        'SYNC_VRC_MIC_STATE': False,
    }


def test_mic_only_config_keeps_running_modes(runtime, monkeypatch):
    import audio_capture

    monkeypatch.setattr(config, 'MIC_DEVICE_ID', None)
    monkeypatch.setattr(config, 'MIC_DEVICE_INDEX', None)
    refresh_translator = main.reinitialize_translator_compat
    retry_modes = AsyncMock(wraps=main.set_mode_toggles)
    monkeypatch.setattr(main, 'set_mode_toggles', retry_modes)

    async def maintain(state, **_):
        state._audio_selection = (config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX)
        return True

    monkeypatch.setattr(audio_capture, 'maintain_audio_source', maintain)

    async def run():
        async with runtime.service() as (state, task):
            await eventually(lambda: state.self_warm and state.others_warm and state.recognition_active)
            old_tasks = state.mode_tasks.copy()
            own = state.recognition_instance
            others = state.others_recognition_instance
            wake = Mock(wraps=state.mic_device_changed.set)
            monkeypatch.setattr(state.mic_device_changed, 'set', wake)
            retry_modes.reset_mock()
            bad_response = await runtime.request('POST', '/api/config', {'mic_control': {'mic_device_id': 42}})
            assert bad_response.status_code == 400
            assert config.MIC_DEVICE_ID is None
            wake.assert_not_called()

            config.MIC_DEVICE_INDEX = 4
            others_frames = others.send_audio_frame.call_count
            response = await runtime.request('POST', '/api/config', {'mic_control': {'mic_device_id': 'unplugged-device'}})
            assert response.status_code == 200
            assert config.MIC_DEVICE_ID == 'unplugged-device'
            assert config.MIC_DEVICE_INDEX is None
            await eventually(lambda: wake.called and others.send_audio_frame.call_count > others_frames)
            assert state.recognition_instance is own
            assert state.others_recognition_instance is others
            assert state.mode_tasks == old_tasks
            assert state.mode_status == VOICE_MODES
            assert not task.done()
            refresh_translator.assert_not_called()
            retry_modes.assert_not_awaited()

    asyncio.run(run())


def test_warm_toggle_gates_audio_and_keeps_shared_runtime(runtime):
    async def run():
        async with runtime.service() as (state, task):
            await eventually(lambda: state.self_warm and state.others_warm and state.recognition_active)
            own, others = state.recognition_instance, state.others_recognition_instance
            await eventually(lambda: own.send_audio_frame.called and others.send_audio_frame.called)
            warm_tasks = state.mode_tasks.copy()
            generation = state.audio_send_generation
            mute_delay = state.mute_delay_task = asyncio.create_task(asyncio.sleep(60))
            state.update_subtitles('old', 'old', True)

            # Provider shutdown can stall. The HTTP gate must still close both lanes immediately.
            release = Event()
            others.stop.side_effect = lambda: release.wait(2)
            try:
                began = monotonic()
                result = await runtime.request('POST', '/api/toggles', ALL_OFF)
                elapsed = monotonic() - began
                assert elapsed < 0.5 and not release.is_set()
                assert result.status_code == 200
                assert result.json['toggles'] == ALL_OFF
                assert result.json['modes'] == dict.fromkeys(VOICE_MODES, 'stopped')
                assert result.json['lifecycle'] == 'running'
                assert not task.done() and not state.stop_event.is_set()
                assert state.audio_send_generation > generation
                assert state.recognition_callback._closed and state.subtitles_state['original'] == ''
                assert mute_delay.cancelled()
                await eventually(lambda: own.pause.called and others.stop.called)
                audio_counts = own.send_audio_frame.call_count, others.send_audio_frame.call_count
                vad_counts = runtime.self_vad.process_chunk.call_count, runtime.others_vad.process_chunk.call_count
                reads = runtime.stream.read.call_count, runtime.capture.read.call_count
                await asyncio.sleep(0.04)
                assert audio_counts == (own.send_audio_frame.call_count, others.send_audio_frame.call_count)
                assert vad_counts == (runtime.self_vad.process_chunk.call_count, runtime.others_vad.process_chunk.call_count)
                assert reads[0] < runtime.stream.read.call_count and reads[1] < runtime.capture.read.call_count
                result = await runtime.request('POST', '/api/vr/spatial-translate', {'capture_id': 1, 'blocks': ['Text']})
                assert result.status_code == 409 and result.json['error_code'] == 'screenshot_disabled'
                others.callback.on_result(SimpleNamespace(text='stale', is_final=True))
                assert not state.others_subtitles_state['lines']
            finally:
                release.set()
                others.stop.side_effect = others.callback.on_session_stopped

            timings = []
            for enabled in (True, False, True, False, True):
                began = monotonic()
                result = await runtime.request('POST', '/api/toggles', ALL_ON if enabled else ALL_OFF)
                timings.append(monotonic() - began)
                assert result.json['modes'] == dict.fromkeys(VOICE_MODES, 'running' if enabled else 'stopped')
            assert median(timings) < 0.05
            await eventually(lambda: own.resume.called and state.recognition_active and others.start.call_count >= 2)
            assert state.mode_tasks == warm_tasks
            assert state.stream is runtime.stream
            assert state.self_warm and state.others_warm
            assert not state.recognition_callback._closed
            runtime.init.assert_awaited_once()
            runtime.close.assert_not_awaited()
            runtime.capture.start.assert_called_once_with(42)
            runtime.capture.stop.assert_not_called()
            runtime.osc.start_server.assert_awaited_once()
            runtime.osc.stop_server.assert_not_awaited()
            runtime.ipc_factory.assert_called_once()
            runtime.ipc.stop.assert_not_awaited()
            runtime.build_translator.assert_called_once()
            runtime.build_self.assert_called_once()
            runtime.build_others.assert_called_once()
            for path in ('/api/toggles', '/api/status', '/api/subtitles'):
                payload = (await runtime.request('GET', path)).json
                assert payload['toggles'] == ALL_ON and payload['sync_vrc_mic_state'] is False
            assert web._vr_payload()['toggles'] == ALL_ON

            # Legacy mode requests can reuse the warmed lane. Stopping the final
            # enabled voice mode explicitly shuts down the service.
            assert (await runtime.request('POST', '/api/modes/stop', {'modes': ['self']})).json['success']
            assert (await runtime.request('POST', '/api/modes/start', {
                'modes': ['self'], 'bypass_osc_udp_port_check': True,
            })).json['success']
            assert state.mode_tasks == warm_tasks
            assert (await runtime.request('POST', '/api/modes/stop', {'modes': ['self', 'others']})).json['success']
            await asyncio.wait_for(asyncio.shield(task), 3)
            runtime.close.assert_awaited_once()
            runtime.capture.stop.assert_called_once()
            runtime.ipc.stop.assert_awaited_once()
            runtime.osc.stop_server.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize('pushed_mute', [None, True], ids=['vrchat-absent', 'osc-muted'])
def test_mic_sync_is_opt_in_and_hot_applied(runtime, monkeypatch, pushed_mute):
    async def run():
        runtime.osc.last_mute_value = pushed_mute
        async with runtime.service(initial_modes=('self',)) as (state, _):
            await eventually(lambda: state.recognition_active)
            recognizer = state.recognition_instance
            osc_callback = runtime.osc.set_mute_callback.call_args.args[0]
            osc_callback(True)
            await asyncio.sleep(0.02)
            assert state.recognition_active
            runtime.mic.assert_not_called()
            recognizer.pause.assert_not_called()
            assert web._vr_payload()['self']['mic_open'] is True

            response = await runtime.request('POST', '/api/vrchat/mic-setting', {'enable_mic_control': True})
            assert response.status_code == 200 and response.json['sync_vrc_mic_state'] is True
            assert not state.recognition_active and web._vr_payload()['self']['mic_open'] is False
            assert is_effective_mic_control_enabled('local') and config.ENABLE_MIC_CONTROL
            recognizer.pause.assert_called_once()
            runtime.mic.assert_called_once()

            response = await runtime.request('POST', '/api/config', {'sync_vrc_mic_state': False})
            assert response.json['sync_vrc_mic_state'] is False
            await eventually(lambda: state.recognition_active)
            recognizer.resume.assert_called_once()
            assert (await runtime.request('GET', '/api/vrchat/mic-status')).json['live_open'] is True
            assert (await runtime.request('POST', '/api/vrchat/mic-setting', {'sync_vrc_mic_state': True})).json['success']
            assert not state.recognition_active

            osc_callback(False)
            await eventually(lambda: state.recognition_active)
            monkeypatch.setattr(config, 'MUTE_DELAY_SECONDS', 1)
            osc_callback(True)
            await eventually(lambda: state.mute_delay_task is not None)
            pending = state.mute_delay_task
            response = await runtime.request('POST', '/api/config', {'mic_control': {'sync_vrc_mic_state': False}})
            assert response.status_code == 200 and response.json['sync_vrc_mic_state'] is False
            await eventually(lambda: pending.cancelled())
            assert state.recognition_active and state.vrchat_mic_open
            assert config.SYNC_VRC_MIC_STATE is config.ENABLE_MIC_CONTROL is False
            assert web._vr_payload()['self']['mic_open'] is True
            payload = (await runtime.request('GET', '/api/config')).json
            assert payload['mic_control']['enable_mic_control'] is False
            assert payload['mic_control']['sync_vrc_mic_state'] is False

    asyncio.run(run())


def test_qwen_standby_closes_current_and_finishing_websockets():
    from speech_recognizers.base_speech_recognizer import MonoAudioSpeechRecognizer
    from speech_recognizers.qwen_speech_recognizer import QwenSpeechRecognizer
    from speech_recognizers.session_switch import suspend_recognizer_for_standby

    recognizer = QwenSpeechRecognizer(callback=Mock(), enable_turn_detection=False)
    active, finishing = Mock(), Mock()
    finishing_adapter = recognizer._create_adapter()
    finishing_adapter.attach_conversation(finishing)
    timer, finished = Mock(), Event()
    recognizer._closing_conversations[finishing_adapter] = finishing, timer, finished
    recognizer._conversation = active
    recognizer._should_run = True

    suspend_recognizer_for_standby(MonoAudioSpeechRecognizer(recognizer), 'qwen')

    active.close.assert_called_once()
    finishing.close.assert_called_once()
    active.commit.assert_not_called()
    active.end_session_async.assert_not_called()
    timer.cancel.assert_called_once()
    assert finished.is_set()
    assert recognizer._conversation is None and not recognizer._should_run


@pytest.mark.parametrize('backend', ['custom_audio', 'custom_stt'])
def test_http_asr_standby_discards_unsubmitted_audio(backend, monkeypatch):
    from speech_recognizers import custom_openai_speech_recognizer as custom
    from speech_recognizers.base_speech_recognizer import MonoAudioSpeechRecognizer
    from speech_recognizers.session_switch import suspend_recognizer_for_standby

    post = Mock(side_effect=AssertionError('standby must not send buffered audio'))
    monkeypatch.setattr(custom.requests, 'post', post)
    builder = custom.CustomAudioRecognizer if backend == 'custom_audio' else custom.CustomSttRecognizer
    params = {'target_language': 'en'} if backend == 'custom_audio' else {}
    recognizer = MonoAudioSpeechRecognizer(builder(
        Mock(), base_url='https://example.invalid', api_key=uuid4().hex, model='test', **params,
    ))
    recognizer.start()
    recognizer.send_audio_frame(b'\x01\x00' * 512)
    suspend_recognizer_for_standby(recognizer, backend)
    post.assert_not_called()


def test_missing_cloud_credentials_stand_by_then_activate_without_restarting(runtime, monkeypatch):
    monkeypatch.setattr(config, 'PREFERRED_ASR_BACKEND', 'qwen')
    monkeypatch.setattr(config, 'DASHSCOPE_API_KEY', '')

    async def run():
        async with runtime.service() as (state, task):
            assert state.self_enabled and state.others_enabled
            assert all(status.startswith('standby') for status in state.mode_status.values())
            runtime.build_self.assert_not_called()
            runtime.build_others.assert_not_called()
            invalid = await runtime.request('POST', '/api/toggles', {'self': 'false'})
            assert invalid.status_code == 400 and invalid.json['toggles'] == ALL_ON
            response = await runtime.request('POST', '/api/toggles', {'api_keys': {'dashscope': uuid4().hex}})
            assert response.json['success']
            await eventually(lambda: state.recognition_active and state.others_warm)
            assert state.mode_status == VOICE_MODES
            assert not task.done()
            own = state.recognition_instance
            response = await runtime.request('POST', '/api/toggles', {'self': False})
            assert response.json['modes']['self'] == 'stopped'
            await eventually(lambda: own.stop.called)
            assert not state.recognition_active
            response = await runtime.request('POST', '/api/toggles', {'self': True})
            assert response.json['modes']['self'] == 'running'
            await eventually(lambda: own.start.call_count == 2)
            await eventually(lambda: state.recognition_active)
            runtime.build_self.assert_called_once()
            assert (await runtime.request('POST', '/api/config', {'api_keys': {'dashscope': ''}})).json['success']
            await eventually(lambda: not state.recognition_active and state.mode_status['self'].startswith('standby'))
            assert (await runtime.request('POST', '/api/config', {
                'api_keys': {'dashscope': uuid4().hex},
            })).json['success']
            await eventually(lambda: state.recognition_active and state.recognition_instance is not own)
            runtime.osc.start_server.assert_awaited_once()
            runtime.init.assert_awaited_once()

    asyncio.run(run())


def test_screenshot_only_toggle_does_not_start_voice_service(runtime, monkeypatch):
    start_service = Mock()
    monkeypatch.setattr(web, '_start_service_thread', start_service)

    async def run():
        response = await runtime.request('POST', '/api/toggles', {'screenshot': False})
        assert response.json['toggles'] == {**ALL_ON, 'screenshot': False}
        assert response.json['lifecycle'] == 'stopped'
        assert response.json['modes'] == dict.fromkeys(VOICE_MODES, 'stopped')
        start_service.assert_not_called()

    asyncio.run(run())


def test_legacy_main_exits_after_last_mode_stops(runtime):
    async def run():
        async with runtime.service(warm=False, initial_modes=('self',)) as (state, task):
            assert state.recognition_active
            await main.stop_modes(state, ('self',))
            await asyncio.wait_for(asyncio.shield(task), 3)
            runtime.osc.stop_server.assert_awaited_once()

    asyncio.run(run())
