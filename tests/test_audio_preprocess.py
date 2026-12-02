import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import audio_capture
import config
import audio_preprocess
from audio_preprocess import MicrophoneAudioProcessor, normalize_speech_segment
from local_asr.vad_processor import VADProcessor, _SileroOnnxVAD

RATE = 16000
BLOCK = 1600
SILERO_MODEL = (
    Path(__file__).resolve().parents[1] / 'local_asr' / 'models'
    / 'silero_vad' / 'silero_vad_16k_op15.onnx'
)


def rms(samples):
    return float(np.sqrt(np.mean(samples ** 2)))


def process_blocks(processor, samples):
    return np.concatenate([
        processor.process_float32(samples[start:start + BLOCK])
        for start in range(0, samples.size, BLOCK)
    ])


def quiet_speech():
    time = np.arange(RATE, dtype=np.float32) / RATE
    harmonics = sum(
        np.sin(2 * np.pi * 170 * harmonic * time) / harmonic
        for harmonic in range(1, 9)
    )
    speech = harmonics * (0.65 + 0.35 * np.sin(2 * np.pi * 5 * time))
    return speech * (10 ** (-26 / 20) / rms(speech))


def test_quiet_speech_reaches_target_and_gain_survives_a_pause():
    processor = MicrophoneAudioProcessor()
    audio = quiet_speech()
    output = process_blocks(processor, audio)
    assert 0.105 < rms(output[-4 * BLOCK:]) < 0.14
    assert np.max(np.abs(output)) < 0.85
    assert rms(output[-BLOCK:]) > 2 * rms(audio[-BLOCK:])
    vad = VADProcessor()
    vad.energy_threshold = 0.1
    assert vad._energy_confidence(output[-512:]) > 2 * vad._energy_confidence(audio[-512:])

    learned_gain = processor._auto_gain
    silence = np.zeros(BLOCK, np.float32)
    for _ in range(60 * RATE // BLOCK):
        processor.process_float32(silence)
        assert processor._auto_gain == learned_gain
    processor.reset()
    np.testing.assert_array_equal(
        processor.process_float32(audio[:BLOCK]),
        MicrophoneAudioProcessor().process_float32(audio[:BLOCK]),
    )


@pytest.mark.parametrize('noise_rms', [0.0, 0.0005, 0.0015])
def test_silence_and_noise_do_not_increase_gain(noise_rms):
    processor = MicrophoneAudioProcessor()
    audio = np.random.default_rng(42).normal(0, noise_rms, 2 * RATE).astype(np.float32)
    output = process_blocks(processor, audio)
    assert rms(output) <= rms(audio)
    assert processor._auto_gain == 1.0


@pytest.mark.parametrize('gain_db', [12.0, 24.0])
def test_manual_boost_with_agc_uses_raw_noise_gate_and_preserves_speech(gain_db):
    processor = MicrophoneAudioProcessor(gain_db=gain_db)
    noise = np.random.default_rng(42).normal(0, 0.0012, RATE).astype(np.float32)
    assert rms(process_blocks(processor, noise)) <= rms(noise)
    assert processor._auto_gain == 1.0

    speech = quiet_speech()
    speech *= 0.2 / np.max(np.abs(speech))
    speech = np.tile(speech, 2)
    processor.reset()
    reference = MicrophoneAudioProcessor()._highpass(speech)
    blocks = []
    for start in range(0, len(speech), BLOCK):
        window = slice(start, start + BLOCK)
        old_gain = processor._auto_gain
        blocks.append(processor.process_float32(speech[window]))
        assert processor.meter_snapshot()['clipped'] is False
        reference[window] *= np.linspace(old_gain, processor._auto_gain, BLOCK + 1)[1:]
    output = np.concatenate(blocks)
    assert np.max(np.abs(output)) <= 0.92
    snr = 20 * np.log10(rms(reference) / rms(output - reference))
    assert snr > 30


def test_meter_reports_live_levels_and_expires(monkeypatch):
    monkeypatch.setattr(audio_preprocess, 'time', SimpleNamespace(monotonic=lambda: 10.0))
    processor = MicrophoneAudioProcessor()
    idle = dict(active=False, level=0.0, raw_level=0.0, peak=0.0, gain_db=0.0, clipped=False)
    assert processor.meter_snapshot() == idle
    process_blocks(processor, quiet_speech())
    live = processor.meter_snapshot(now=11.5)
    assert live['active']
    assert 0 < live['raw_level'] < live['level'] < 1
    assert live['gain_db'] > 0
    assert 0 < live['peak'] < 1
    assert not live['clipped']
    assert processor.meter_snapshot(now=11.501) == idle
    assert processor.meter_snapshot(now=10.5, stale_after=0.1) == idle
    processor.reset()
    assert processor.meter_snapshot() == idle


@pytest.mark.parametrize('pcm16', [False, True])
def test_meter_works_in_passthrough(pcm16):
    processor = MicrophoneAudioProcessor(auto_gain=False)
    if pcm16:
        audio = np.array([-8192, 8192], dtype=np.int16).tobytes()
        assert processor.process_pcm16(audio) is audio
    else:
        audio = np.array([-0.25, 0.25], dtype=np.float32)
        assert processor.process_float32(audio) is audio
    assert processor.meter_snapshot() == dict(
        active=True, level=0.877, raw_level=0.877, peak=0.25, gain_db=0.0, clipped=False,
    )


def test_mic_level_endpoint(monkeypatch):
    import app_state
    from ui import app as web

    state = SimpleNamespace(mode_status={'self': 'running'}, audio_processor=None)
    monkeypatch.setattr(app_state, 'get_state', lambda: state)
    monkeypatch.setattr(web, '_get_service_lifecycle', lambda: 'running')
    client = web.app.test_client()
    processor = MicrophoneAudioProcessor(auto_gain=False)

    response = client.get('/api/audio/mic-level')
    assert response.status_code == 200
    idle = processor.meter_snapshot()
    assert response.get_json() == idle

    state.audio_processor = processor
    processor.process_float32(np.array([0.25], dtype=np.float32))
    assert client.get('/api/audio/mic-level').get_json() == processor.meter_snapshot()
    state.mode_status['self'] = 'stopped'
    assert client.get('/api/audio/mic-level').get_json() == idle


@pytest.mark.skipif(not SILERO_MODEL.is_file(), reason='Silero ONNX model unavailable')
def test_silero_stays_below_threshold_on_processed_silence_and_noise():
    pytest.importorskip('onnxruntime')
    vad = _SileroOnnxVAD(str(SILERO_MODEL))
    noise = np.random.default_rng(42).normal(0, 0.0015, RATE).astype(np.float32)
    processor = MicrophoneAudioProcessor()
    output = process_blocks(processor, np.concatenate([np.zeros(RATE, np.float32), noise]))
    probabilities = [
        vad.probability(output[start:start + 512], RATE)
        for start in range(0, output.size, 512)
    ]
    assert max(probabilities) < 0.25


def test_transient_reduces_learned_gain_and_pcm_does_not_wrap():
    processor = MicrophoneAudioProcessor()
    process_blocks(processor, quiet_speech())
    learned_gain = processor._auto_gain
    audio = np.zeros(BLOCK, dtype=np.int16)
    audio[8] = 32767
    audio[808] = -32768
    output = np.frombuffer(processor.process_pcm16(audio.tobytes()), dtype=np.int16)
    assert processor._auto_gain < learned_gain
    assert output[8] > 29000
    assert output[808] < -29000
    assert np.max(np.abs(output.astype(np.int32))) <= round(0.98 * 32768)


def test_highpass_rejects_dc_and_rumble_and_preserves_speech_band():
    time = np.arange(2 * BLOCK, dtype=np.float32) / RATE
    dc = np.full(time.size, 0.1, dtype=np.float32)
    rumble = 0.1 * np.sin(2 * np.pi * 30 * time)
    speech = 0.1 * np.sin(2 * np.pi * 1000 * time)
    ratios = []
    for audio in (dc, rumble, speech):
        processor = MicrophoneAudioProcessor(max_auto_gain=1.0)
        output = process_blocks(processor, audio)
        np.testing.assert_array_equal(
            output, MicrophoneAudioProcessor(max_auto_gain=1.0).process_float32(audio),
        )
        ratios.append(rms(output[-BLOCK:]) / rms(audio[-BLOCK:]))
    assert ratios[0] < 1e-5
    assert ratios[1] < 0.37
    assert 0.97 < ratios[2] <= 1.0


def test_disabled_passthrough_manual_gain_and_soft_knee():
    processor = MicrophoneAudioProcessor(auto_gain=False)
    audio = np.array([0.05, 0.1, 0.25, -0.5], dtype=np.float32)
    pcm = np.array([-32768, 1, 32767], dtype=np.int16).tobytes()
    assert processor.process_float32(audio) is audio
    assert processor.process_pcm16(pcm) is pcm
    assert processor.process_pcm16(b'') == b''
    empty = np.empty(0, dtype=np.float32)
    assert processor.process_float32(empty) is empty

    processor.configure(gain_db=12)
    output = processor.process_float32(audio)
    np.testing.assert_allclose(output[:2], audio[:2] * 10 ** (12 / 20), rtol=1e-6)
    assert 0.85 < output[2] < -output[3] <= 0.98 + 1e-7
    processor.configure(gain_db=30)
    assert processor.gain_db == 24
    processor.configure(gain_db=-5)
    assert processor.process_pcm16(pcm) is pcm


def test_segment_normalization_only_boosts_quiet_speech():
    speech = quiet_speech()
    quiet = speech * (0.015 / rms(speech))
    output = normalize_speech_segment(quiet)
    assert output.dtype == np.float32
    assert rms(output) == pytest.approx(0.10)
    assert np.max(np.abs(output)) < 0.85
    for level in (0.12, 0.0002):
        audio = speech * (level / rms(speech))
        assert normalize_speech_segment(audio) is audio
    peaky = np.zeros(BLOCK, dtype=np.float32)
    peaky[0] = 0.4
    assert normalize_speech_segment(peaky) is peaky


@pytest.mark.parametrize(
    'prefer_native,rejected_rate,expected_rates',
    [
        (True, None, [44100]),
        (True, 44100, [44100, RATE]),
        (False, None, [RATE]),
        (False, RATE, [RATE, 44100]),
    ],
)
def test_capture_rate_negotiation(monkeypatch, prefer_native, rejected_rate, expected_rates):
    stream = Mock()
    microphone = Mock()
    microphone.get_device_info_by_index.return_value = {
        'prefer_native_rate': prefer_native,
        'defaultSampleRate': 44100,
        'maxInputChannels': 2,
        'capture_all_channels': prefer_native,
    }

    def open_stream(**kwargs):
        if kwargs['rate'] == rejected_rate:
            raise OSError('rate rejected')
        return stream

    microphone.open.side_effect = open_stream
    devices = Mock(supports_hotplug=prefer_native)
    devices.acquire.return_value = (microphone, 0)
    resampler = Mock()
    monkeypatch.setattr(audio_capture, 'audio_devices', devices)
    monkeypatch.setattr(audio_capture, 'AudioResampler', resampler)
    monkeypatch.setattr(config, 'SAMPLE_RATE', RATE)
    monkeypatch.setattr(config, 'BLOCK_SIZE', BLOCK)

    with ThreadPoolExecutor(max_workers=1) as executor:
        old_processor = MicrophoneAudioProcessor()
        state = SimpleNamespace(
            audio_executor=executor, ensure_audio_executor=lambda: None,
            debug_pre_audio_recorder=None, debug_audio_recorder=None,
            audio_processor=old_processor,
        )
        assert asyncio.run(audio_capture.init_audio_stream(state)) is stream
        assert state.audio_processor is not old_processor
        final_rate = expected_rates[-1]
        assert state.input_sample_rate == final_rate
        assert state.input_block_size == round(BLOCK * final_rate / RATE)
        assert state.resampler is (resampler.return_value if final_rate != RATE else None)
        asyncio.run(audio_capture.close_audio_stream(state))
        assert state.audio_processor is None

    assert [call.kwargs['rate'] for call in microphone.open.call_args_list] == expected_rates
    if 44100 in expected_rates:
        resampler.assert_called_once_with(44100, RATE, quality='HQ')
    else:
        resampler.assert_not_called()


def test_read_downmixes_resamples_and_hot_applies_gain_before_debug_write(monkeypatch):
    stereo = np.array([100, 300], dtype=np.int16).tobytes()
    mono = np.array([200], dtype=np.int16).tobytes()
    resampled = np.array([300], dtype=np.int16).tobytes()
    expected = np.array([1194], dtype=np.int16).tobytes()
    processor = Mock(wraps=MicrophoneAudioProcessor())
    recorder = Mock()
    monkeypatch.setattr(config, 'MIC_AUTO_GAIN', False)
    monkeypatch.setattr(config, 'MIC_GAIN_DB', 12.0)

    with ThreadPoolExecutor(max_workers=1) as executor:
        state = SimpleNamespace(
            stream=Mock(read=Mock(return_value=stereo)), input_block_size=1,
            audio_closing=False, audio_executor=executor, capture_channels=2,
            resampler=Mock(resample=Mock(return_value=resampled)),
            debug_pre_audio_recorder=None, debug_audio_recorder=recorder,
            audio_processor=processor,
        )
        assert asyncio.run(audio_capture.read_audio_data(state)) == expected
    state.resampler.resample.assert_called_once_with(mono)
    processor.configure.assert_called_once_with(auto_gain=False, gain_db=12.0)
    processor.process_pcm16.assert_called_once_with(resampled)
    recorder.write.assert_called_once_with(expected)


def test_microphone_gain_config_api_round_trip_and_clamping():
    from ui import app as web

    client = web.app.test_client()
    snapshot = web._snapshot_runtime_config()
    try:
        defaults = client.get('/api/config/defaults').get_json()['mic_control']
        assert defaults['mic_auto_gain'] is True
        assert defaults['mic_gain_db'] == 0.0

        response = client.post('/api/config', json={'mic_control': {
            'mic_auto_gain': False, 'mic_gain_db': 30,
        }})
        assert response.status_code == 200
        mic = client.get('/api/config').get_json()['mic_control']
        assert mic['mic_auto_gain'] is False
        assert mic['mic_gain_db'] == 24.0

        response = client.post('/api/config', json={'mic_control': {'mic_gain_db': -2}})
        assert response.status_code == 200
        mic = client.get('/api/config').get_json()['mic_control']
        assert mic['mic_auto_gain'] is False
        assert mic['mic_gain_db'] == 0.0

        for invalid in ({'mic_auto_gain': 'false'}, {'mic_gain_db': 'nan'}, {'mic_gain_db': None}):
            response = client.post('/api/config', json={'mic_control': invalid})
            assert response.status_code == 400
            assert client.get('/api/config').get_json()['mic_control'] == mic
    finally:
        web._restore_runtime_config(snapshot)
