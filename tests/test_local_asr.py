from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import config
from local_asr.model_manager import prepare_engine
from local_asr.vad_processor import VADProcessor
from speech_recognizers.base_speech_recognizer import SpeechRecognitionCallback
from speech_recognizers.local_speech_recognizer import (
    LOCAL_VAD_CHUNK_SAMPLES,
    LocalSpeechRecognizer,
)
from speech_recognizers.session_switch import SessionCallback


@pytest.mark.parametrize(("model", "engine", "expected"), [
    ("qwen", None, ("qwen", None)),
    ("qwen3-asr-flash-realtime", None, ("qwen", None)),
    ("qwen_audio3", None, ("qwen_audio3", None)),
    ("dashscope", None, ("dashscope", None)),
    ("custom_stt", None, ("custom_stt", None)),
    ("local", "qwen3-asr", ("local", "qwen3-asr")),
    ("local:sensevoice", "qwen3-asr", ("local", "sensevoice")),
    ("local:qwen3-asr", "sensevoice", ("local", "qwen3-asr")),
])
def test_asr_model_resolution(model, engine, expected):
    assert config.resolve_asr_model(config.normalize_asr_model(model, engine), international=False) == expected


def test_asr_model_api_and_legacy_preset_migration(monkeypatch):
    from presets import snapshot_current_to_preset_dict
    from others_pipeline import resolve_others_asr
    from ui import app as web

    for name, value in {
        "PREFERRED_ASR_BACKEND": "qwen_audio3", "OTHERS_ASR_BACKEND": "",
        "LOCAL_ASR_ENGINE": "sensevoice", "CONFIG_APPLIED_AT_MS": 0,
    }.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(web, "_get_service_lifecycle", lambda: "stopped")
    client = web.app.test_client()
    assert client.post("/api/config", json={
        "api": {"mode": "custom"}, "asr": {"model": "qwen", "preferred_backend": "custom_stt"},
        "others_translation": {"asr_model": "local:qwen3-asr"},
    }).status_code == 200
    assert config.selected_asr_models() == ("qwen", "local:qwen3-asr")
    assert config.LOCAL_ASR_ENGINE == "sensevoice"
    assert resolve_others_asr() == ("local", "qwen3-asr")
    result = client.post("/api/asr/models", json={"self_model": "local:sensevoice"})
    assert result.json["effective_others"] == "local:qwen3-asr"
    assert client.post("/api/asr/models", json={"others_model": ""}).json["effective_others"] == "local:sensevoice"
    assert config.resolve_asr_model("dashscope", international=True) == ("qwen_audio3", None)
    assert snapshot_current_to_preset_dict({
        "ASR_BACKEND": "local", "LOCAL_ASR_ENGINE": "qwen3-asr", "OTHERS_ASR_BACKEND": "qwen",
    }) == {"ASR_MODEL": "local:qwen3-asr", "OTHERS_ASR_MODEL": "qwen"}


def test_missing_explicit_local_weights_never_select_cloud(monkeypatch, tmp_path):
    import main
    from local_asr import model_manager
    from speech_recognizers import recognizer_factory

    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_manager, "PACKAGE_DIR", tmp_path)
    create = Mock()
    monkeypatch.setattr(main, "create_recognizer", create)
    assert recognizer_factory.select_backend("local:sensevoice", config.VALID_ASR_BACKENDS) == "local"
    with pytest.raises(RuntimeError, match="SenseVoice"):
        main._build_self_asr(None, ("local", "sensevoice"), None, active=False)
    create.assert_not_called()


def test_auto_asr_switches_with_api_mode_and_preserves_explicit_choice(monkeypatch):
    import main
    from app_state import AppState
    from ui import app as web

    snapshot = web._snapshot_runtime_config()
    monkeypatch.setattr(web, '_get_service_lifecycle', lambda: 'running')
    state = AppState()
    monkeypatch.setattr('app_state.get_state', lambda: state)
    switch = Mock()
    monkeypatch.setattr(main, 'submit_asr_switch', switch)
    config.API_MODE = 'bailian'
    config.PREFERRED_ASR_BACKEND = config.OTHERS_ASR_BACKEND = ''
    config.CUSTOM_API_BASE_URL = 'https://example.invalid/v1'
    client = web.app.test_client()
    try:
        def post(data):
            assert client.post('/api/config', json=data).get_json()['success']

        def assert_auto(backend):
            assert client.get('/api/config').json['asr']['model'] == ''
            models = client.get('/api/asr/models').json
            assert (models['self_model'], models['others_model']) == ('', '')
            assert (models['effective_self'], models['effective_others']) == (backend, backend)

        assert_auto('qwen_audio3')
        post({'api': {'mode': 'custom'}, 'asr': {'model': ''}})
        assert_auto('custom_stt')
        post({'api': {'mode': 'bailian'}})
        assert_auto('qwen_audio3')
        assert switch.call_count == 2
        switch.assert_called_with('', '', endpoint_changed=False)

        post({'asr': {'model': 'local:sensevoice'}})
        switch.reset_mock()
        post({'api': {'mode': 'custom'}})
        models = client.get('/api/asr/models').json
        assert models['self_model'] == models['effective_others'] == 'local:sensevoice'
        switch.assert_not_called()

        post({'asr': {'model': ''}})
        switch.side_effect = RuntimeError('switch failed')
        rejected = client.post('/api/config', json={'api': {'mode': 'bailian'}})
        assert rejected.json['message_id'] == 'msg.asrSwitchFailed'
        assert config.API_MODE == 'custom'
        assert_auto('custom_stt')
    finally:
        web._restore_runtime_config(snapshot)


@pytest.mark.parametrize("failure", [None, "self_load", "others_start"])
def test_running_asr_switch_waits_and_rolls_back_all_lanes(monkeypatch, failure):
    import main
    from app_state import AppState

    async def exercise():
        state = AppState()
        state.mode_status.update(self="running", others="running")
        state.others_capture_status = "capturing"
        state.recognition_active = state.recognition_started = True
        state.self_asr_selection = state.others_asr_selection = ("qwen", None)
        old_self, old_others = Mock(), Mock()
        state.recognition_instance = old_self
        state.others_recognition_instance = old_others
        state.recognition_callback = Mock()
        state.self_asr_callback = SessionCallback(state.recognition_callback, "qwen", active=True)
        gate = SessionCallback(Mock(), "local")
        start_entered, allow_ready = Event(), Event()
        replacement = Mock()

        def start():
            start_entered.set()
            assert allow_ready.wait(timeout=5)
            gate.on_session_started()

        def build(state_arg, selection, loop, *, active):
            assert selection == ("local", "sensevoice") and not active
            if failure == "self_load":
                raise RuntimeError("model cannot load")
            replacement.start.side_effect = start
            return replacement, Mock(), gate, None, None

        next_others = Mock()
        next_others_gate = SessionCallback(Mock(), "local")

        async def prepare_others(selection):
            assert selection == ("local", "qwen3-asr")
            if failure == "others_start":
                raise RuntimeError("replacement could not start")
            next_others_gate.on_session_started()
            return next_others, next_others_gate, install_others

        def install_others(started):
            assert started
            state.others_recognition_instance = next_others
            return old_others

        state.prepare_others_asr = prepare_others
        monkeypatch.setattr(main, "_build_self_asr", build)
        switch = asyncio.create_task(main.switch_asr_models(
            state, ("local", "sensevoice"), ("local", "qwen3-asr"),
        ))
        try:
            if failure != "self_load":
                assert await asyncio.to_thread(start_entered.wait, 5)
                assert state.recognition_instance is old_self
                assert state.others_recognition_instance is old_others
                allow_ready.set()
            if failure:
                with pytest.raises(RuntimeError, match="load|start"):
                    await switch
                assert state.recognition_instance is old_self
                assert state.others_recognition_instance is old_others
                old_self.stop.assert_not_called()
                old_others.stop.assert_not_called()
                if failure == "others_start":
                    replacement.stop.assert_called_once()
            else:
                await switch
                assert state.recognition_instance is replacement
                assert state.others_recognition_instance is next_others
                assert state.self_asr_selection == ("local", "sensevoice")
                old_self.stop.assert_called_once()
                old_others.stop.assert_called_once()
        finally:
            allow_ready.set()
            for executor in (state.executor, state.audio_executor, state.asr_send_executor):
                executor.shutdown()

    asyncio.run(exercise())


def test_cloud_startup_requires_provider_acknowledgment():
    callback = SessionCallback(Mock(), "qwen")
    recognizer = Mock()

    def reject():
        callback.on_session_started()
        callback.on_error(RuntimeError("server rejected startup"))

    recognizer.start.side_effect = reject
    with pytest.raises(RuntimeError, match="server rejected startup"):
        callback.start_and_wait(recognizer)


def test_download_route_reserves_under_lock_before_worker_runs(monkeypatch):
    from local_asr import model_manager
    from ui import app as web

    workers = []
    requests_ready = Barrier(2)

    class DeferredThread:
        def __init__(self, *, target, args, **kwargs):
            workers.append((target, args))

        def start(self):
            pass

    monkeypatch.setattr(model_manager, "Thread", DeferredThread)
    monkeypatch.setattr(model_manager, "_download_state", {"running": False})
    monkeypatch.setattr(model_manager, "_download_errors", {})

    def request(engine):
        requests_ready.wait(timeout=5)
        return web.app.test_client().post("/api/local-asr/download", json={"engine": engine}).status_code

    with ThreadPoolExecutor(2) as executor:
        statuses = list(executor.map(request, ("sensevoice", "qwen3-asr")))
    assert sorted(statuses) == [200, 409]
    assert len(workers) == 1
    assert model_manager.get_download_status()["running"] is True


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_WAV = PROJECT_ROOT / "temp" / "录音.wav"
LONG_AUDIO = PROJECT_ROOT / "temp" / "tests" / "14min_01.flac"


def load_audio_file(path: Path, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            frames = wav_file.getnframes()
            if max_seconds is not None:
                frames = min(frames, int(sample_rate * max_seconds))
            raw = wav_file.readframes(frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            channels = wav_file.getnchannels()
            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)
            return audio, sample_rate

    import soundfile as sf

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if max_seconds is not None:
        audio = audio[: int(sample_rate * max_seconds)]
    return audio.astype(np.float32), sample_rate


def chunk_pcm16(audio: np.ndarray, chunk_samples: int = LOCAL_VAD_CHUNK_SAMPLES) -> list[bytes]:
    audio16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    chunks: list[bytes] = []
    for offset in range(0, len(audio16), chunk_samples):
        chunk = audio16[offset : offset + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        chunks.append(chunk.tobytes())
    return chunks


class CollectingCallback(SpeechRecognitionCallback):
    def __init__(self) -> None:
        self.events = []
        self.errors = []
        self.started = 0
        self.stopped = 0

    def on_session_started(self) -> None:
        self.started += 1

    def on_session_stopped(self) -> None:
        self.stopped += 1

    def on_error(self, error: Exception) -> None:
        self.errors.append(error)

    def on_result(self, event) -> None:
        self.events.append(event)


class _StubEngine:
    def __init__(self) -> None:
        self.calls = 0
        self.language = "auto"

    def set_language(self, language: str) -> None:
        self.language = language

    def unload(self) -> None:
        return None

    def transcribe(self, audio: np.ndarray) -> dict | None:
        self.calls += 1
        if self.calls == 1:
            return {"text": "第一句，第二句", "language": "zh", "language_name": "zh"}
        return {"text": "最终一句", "language": "zh", "language_name": "zh"}


@pytest.mark.parametrize('voiced_chunks, keep', [({0, 1, 3, 4, 6, 7, 10}, True), ({0, 10}, False)])
def test_vad_density_excludes_trailing_silence(voiced_chunks, keep):
    vad = VADProcessor(min_speech_duration=0.35, pre_speech_duration=0)
    vad.mode = 'energy'
    silence = np.zeros(LOCAL_VAD_CHUNK_SAMPLES, dtype=np.float32)
    speech = np.full_like(silence, 0.1)
    for index in range(11):  # ~0.35 seconds of speech or intermittent noise
        assert vad.process_chunk(speech if index in voiced_chunks else silence) is None
    for _ in range(24):
        assert vad.process_chunk(silence) is None
    segment = vad.process_chunk(silence)  # 0.8 seconds of trailing silence
    if keep:
        assert len(segment) == 36 * LOCAL_VAD_CHUNK_SAMPLES
    else:
        assert segment is None
    assert not vad.is_speaking


def test_pause_drains_audio_in_order_when_worker_is_converting(monkeypatch):
    recognizer = LocalSpeechRecognizer(CollectingCallback())
    recognizer._engine = _StubEngine()
    first_frame = b'\x01\x00'
    converting, release, pause_started, paused = Event(), Event(), Event(), Event()
    actions = []
    convert = recognizer._pcm_to_float32

    def convert_frame(data):
        if data == first_frame:
            converting.set()
            assert release.wait(3)
        return convert(data)

    def pause():
        pause_started.set()
        recognizer.pause()
        paused.set()

    monkeypatch.setattr(recognizer, '_pcm_to_float32', convert_frame)
    monkeypatch.setattr(recognizer, '_feed_samples', lambda samples: actions.extend(samples * 32768))
    monkeypatch.setattr(recognizer, '_finalize_current_segment_locked', lambda: actions.append('final'))
    pause_thread = Thread(target=pause)
    with recognizer._lock:
        recognizer.start()
        for value in (1, 2, 3):
            recognizer.send_audio_frame(value.to_bytes(2, 'little'))
    try:
        assert converting.wait(3)
        pause_thread.start()
        assert pause_started.wait(3)
        assert not paused.wait(0.15)
        release.set()
        assert paused.wait(3)
        recognizer.send_audio_frame(b'\x04\x00')
        assert actions == [1, 2, 3, 'final']
        assert not recognizer._audio_chunks
    finally:
        release.set()
        if pause_thread.ident is not None:
            pause_thread.join(timeout=3)
        recognizer.stop()


def test_flush_pending_recovers_from_error_callback_and_has_timeout(monkeypatch):
    callback = CollectingCallback()
    callback.on_error = Mock(side_effect=RuntimeError('callback failed'))
    recognizer = LocalSpeechRecognizer(callback)
    release = Event()
    audio = np.ones(LOCAL_VAD_CHUNK_SAMPLES, dtype=np.float32)

    def transcribe(samples, *, is_final):
        if samples[0] == 1:
            assert release.wait(3)
            raise ValueError('transcription failed')
        return 'next final', {}

    monkeypatch.setattr(recognizer, '_transcribe', transcribe)
    try:
        recognizer._enqueue_transcribe(audio, is_final=True)
        recognizer._enqueue_transcribe(2 * audio, is_final=True)
        assert recognizer.flush_pending(timeout=0.01) is False
        release.set()
        assert recognizer.flush_pending(timeout=3) is True
        callback.on_error.assert_called_once()
        assert [(event.text, event.is_final) for event in callback.events] == [('next final', True)]
    finally:
        release.set()
        recognizer.stop()


class LocalAsrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SAMPLE_WAV.exists():
            raise unittest.SkipTest(f"缺少测试音频: {SAMPLE_WAV}")
        prepare_engine("sensevoice")

    def setUp(self) -> None:
        self._original_values = {
            "LOCAL_ASR_ENGINE": config.LOCAL_ASR_ENGINE,
            "LOCAL_INCREMENTAL_ASR": config.LOCAL_INCREMENTAL_ASR,
            "LOCAL_INTERIM_INTERVAL": config.LOCAL_INTERIM_INTERVAL,
            "LOCAL_VAD_MODE": config.LOCAL_VAD_MODE,
            "LOCAL_VAD_THRESHOLD": config.LOCAL_VAD_THRESHOLD,
            "LOCAL_VAD_MIN_SPEECH_DURATION": config.LOCAL_VAD_MIN_SPEECH_DURATION,
            "LOCAL_VAD_MAX_SPEECH_DURATION": config.LOCAL_VAD_MAX_SPEECH_DURATION,
            "LOCAL_VAD_SILENCE_DURATION": config.LOCAL_VAD_SILENCE_DURATION,
        }
        config.LOCAL_ASR_ENGINE = "sensevoice"
        config.LOCAL_INCREMENTAL_ASR = True
        config.LOCAL_INTERIM_INTERVAL = 1.5
        config.LOCAL_VAD_MODE = "silero"
        config.LOCAL_VAD_THRESHOLD = 0.50
        config.LOCAL_VAD_MIN_SPEECH_DURATION = 1.0
        config.LOCAL_VAD_MAX_SPEECH_DURATION = 30.0
        config.LOCAL_VAD_SILENCE_DURATION = 0.8

    def tearDown(self) -> None:
        for key, value in self._original_values.items():
            setattr(config, key, value)

    def test_vad_detects_segments_from_sample_audio(self) -> None:
        audio, sample_rate = load_audio_file(SAMPLE_WAV)
        if sample_rate != 16000:
            self.skipTest("测试音频采样率不是 16kHz，当前测试只覆盖 16kHz 路径")

        vad = VADProcessor(
            sample_rate=16000,
            threshold=0.50,
            min_speech_duration=1.0,
            chunk_duration=LOCAL_VAD_CHUNK_SAMPLES / 16000,
        )
        segments = []
        for chunk in np.array_split(audio[: len(audio) - (len(audio) % LOCAL_VAD_CHUNK_SAMPLES)], len(audio) // LOCAL_VAD_CHUNK_SAMPLES):
            seg = vad.process_chunk(chunk.astype(np.float32))
            if seg is not None:
                segments.append(seg)
        flushed = vad.force_flush() if vad._is_speaking else vad.flush()
        if flushed is not None:
            segments.append(flushed)

        self.assertGreaterEqual(len(segments), 1)
        self.assertTrue(any(len(segment) > 16000 for segment in segments))

    def test_local_recognizer_emits_final_result(self) -> None:
        audio, sample_rate = load_audio_file(SAMPLE_WAV)
        if sample_rate != 16000:
            self.skipTest("测试音频采样率不是 16kHz")

        callback = CollectingCallback()
        recognizer = LocalSpeechRecognizer(callback=callback, sample_rate=16000, source_language="auto")
        recognizer.start()
        try:
            for chunk in chunk_pcm16(audio):
                recognizer.send_audio_frame(chunk)
                time.sleep(0.002)
            time.sleep(1.5)
        finally:
            recognizer.stop()

        self.assertFalse(callback.errors)
        self.assertGreaterEqual(callback.started, 1)
        self.assertGreaterEqual(callback.stopped, 1)
        self.assertTrue(any(event.is_final for event in callback.events))
        self.assertTrue(any((event.text or "").strip() for event in callback.events))

    def test_local_recognizer_partial_and_final_path_with_stub_engine(self) -> None:
        audio, sample_rate = load_audio_file(SAMPLE_WAV)
        if sample_rate != 16000:
            self.skipTest("测试音频采样率不是 16kHz")

        callback = CollectingCallback()
        recognizer = LocalSpeechRecognizer(callback=callback, sample_rate=16000, source_language="auto")
        recognizer._engine = _StubEngine()
        recognizer._ensure_engine = lambda: recognizer._engine  # type: ignore[assignment]
        recognizer.start()
        try:
            for chunk in chunk_pcm16(audio[: 16000 * 6]):
                recognizer.send_audio_frame(chunk)
                time.sleep(0.002)
            time.sleep(1.0)
            recognizer.pause()
            recognizer.resume()
        finally:
            recognizer.stop()

        self.assertFalse(callback.errors)
        self.assertTrue(any(not event.is_final for event in callback.events))
        self.assertTrue(any(event.is_final for event in callback.events))

    def test_long_audio_excerpt_vad_or_recognizer_smoke(self) -> None:
        if not LONG_AUDIO.exists():
            self.skipTest(f"缺少长音频样本: {LONG_AUDIO}")
        audio, sample_rate = load_audio_file(LONG_AUDIO, max_seconds=20)
        if sample_rate != 16000:
            self.skipTest("长音频样本采样率不是 16kHz")
        callback = CollectingCallback()
        recognizer = LocalSpeechRecognizer(callback=callback, sample_rate=16000, source_language="auto")
        recognizer._engine = _StubEngine()
        recognizer._ensure_engine = lambda: recognizer._engine  # type: ignore[assignment]
        recognizer.start()
        try:
            for chunk in chunk_pcm16(audio):
                recognizer.send_audio_frame(chunk)
            time.sleep(1.0)
        finally:
            recognizer.stop()
        self.assertTrue(callback.events)


if __name__ == "__main__":
    unittest.main()
