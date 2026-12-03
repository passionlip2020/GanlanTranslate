"""
音频采集模块 - 负责 PyAudio 初始化、音频流管理、重采样和音频捕获任务
"""
import asyncio
import collections
import logging
import time
from typing import Optional

import numpy as np
import pyaudio

import config
from audio_preprocess import MicrophoneAudioProcessor
from audio_resampler import AudioResampler
from audio_debug_recorder import WaveDebugRecorder
from audio_runtime_guard import hold_portaudio
from audio_devices import audio_devices

logger = logging.getLogger(__name__)

RECOGNIZER_CHANNELS = 1
ASR_SEND_QUEUE_SECONDS = 3.0
ASR_SEND_QUEUE_MIN_FRAMES = 10
ASR_MAX_AUDIO_FRAME_BYTES = 16 * 1024
PCM16_SAMPLE_BYTES = 2
MIC_DEVICE_RETRY_SECONDS = 1.0
DASHSCOPE_SERVER_VAD_BACKENDS = frozenset({'qwen_audio3', 'dashscope'})
# VAD 判停前等待发送队列排空的超时：网络劣化/WS 黑洞时 join() 不能无限等待，
# 否则会永久卡死采集主循环
SEND_QUEUE_JOIN_TIMEOUT_SECONDS = 8.0
# send_audio_frame 失败日志的节流间隔，避免死连接时日志风暴
_SEND_FAIL_LOG_INTERVAL_SECONDS = 5.0
_last_send_fail_log_at = 0.0
_send_fail_count_since_log = 0


class _SilenceBurst:
    """A synthetic PCM16 silence task expanded by the sender worker."""

    def __init__(self, total_bytes: int) -> None:
        self.total_bytes = max(0, int(total_bytes))


def _vad_gate_tail_seconds(backend: str) -> float:
    """Return the unpaced silence needed after the local VAD falling edge.

    DashScope Recognition stops receiving real microphone silence as soon as
    the local gate closes. Qwen-Audio-3.1 and Fun-ASR therefore need a complete
    copy of their server-side VAD window, plus the configured safety margin.
    Other online backends retain the legacy margin-only behavior.
    """
    margin_seconds = max(
        0.0,
        float(getattr(config, 'ONLINE_VAD_END_BURST_MS', 200) or 0) / 1000.0,
    )
    if backend not in DASHSCOPE_SERVER_VAD_BACKENDS:
        return margin_seconds

    remote_silence_seconds = config.clamp_vad_silence_duration(
        getattr(config, 'LOCAL_VAD_SILENCE_DURATION', 0.8)
    )
    return remote_silence_seconds + margin_seconds


def _make_silence_burst(seconds: float, sample_rate: int) -> _SilenceBurst:
    sample_count = max(0, int(round(float(seconds) * max(1, int(sample_rate)))))
    return _SilenceBurst(sample_count * PCM16_SAMPLE_BYTES * RECOGNIZER_CHANNELS)


def _iter_silence_burst_frames(burst: _SilenceBurst):
    """Split a silence task into API-safe, sample-aligned frames."""
    frame_alignment = PCM16_SAMPLE_BYTES * RECOGNIZER_CHANNELS
    frame_bytes = ASR_MAX_AUDIO_FRAME_BYTES - (ASR_MAX_AUDIO_FRAME_BYTES % frame_alignment)
    remaining = burst.total_bytes - (burst.total_bytes % frame_alignment)
    while remaining > 0:
        chunk_bytes = min(frame_bytes, remaining)
        yield b'\x00' * chunk_bytes
        remaining -= chunk_bytes


async def _send_queue_payload(state, recognizer, generation: int, payload) -> None:
    frames = (
        _iter_silence_burst_frames(payload)
        if isinstance(payload, _SilenceBurst)
        else (payload,)
    )
    for frame in frames:
        if not (
            getattr(state, 'self_enabled', True)
            and state.recognition_active
            and generation == getattr(state, 'audio_send_generation', 0)
        ):
            break
        # Synthetic tail frames are intentionally sent back-to-back: server
        # VAD needs audio duration, not wall-clock pacing.
        await send_audio_frame_async(state, recognizer, frame, generation=generation)


async def _run_recognizer_control_async(state, recognizer, method_name: str, *, generation=None) -> bool:
    """Run pause/resume in the serialized ASR executor and surface failures."""
    state.ensure_asr_send_executor()
    method = getattr(recognizer, method_name)
    loop = asyncio.get_running_loop()

    def control():
        if generation is not None and (
            not getattr(state, 'self_enabled', True) or generation != getattr(state, 'audio_send_generation', 0)
        ):
            return False
        method()
        return True

    try:
        return await loop.run_in_executor(state.asr_send_executor, control)
    except Exception as exc:
        print(f'[VAD] ASR {method_name} 失败: {exc}')
        return False


def _configured_mic():
    return config.MIC_DEVICE_ID, config.MIC_DEVICE_INDEX


async def init_audio_stream(state, selection=None):
    """异步初始化音频流。

    Args:
        state: AppState 实例，音频设备信息将直接设置到其属性上。
    """
    loop = asyncio.get_event_loop()
    state.ensure_audio_executor()
    state.audio_closing = False
    selection = _configured_mic() if selection is None else selection

    def _init():
        with hold_portaudio("init_audio_stream"):
            state.mic, device_index = audio_devices.acquire(*selection)
            state._audio_hotplug_enabled = audio_devices.supports_hotplug
            target_rate = int(config.SAMPLE_RATE)
            target_channels = RECOGNIZER_CHANNELS

            def _get_device_info(idx: Optional[int]) -> Optional[dict]:
                try:
                    return (
                        state.mic.get_device_info_by_index(int(idx))
                        if idx is not None
                        else state.mic.get_default_input_device_info()
                    )
                except Exception:
                    return None

            def _resolve_capture_channels(info: Optional[dict]) -> int:
                requested_channels = target_channels
                if not info:
                    return requested_channels

                max_in = int(info.get('maxInputChannels', 0) or 0)
                if info.get('capture_all_channels'):
                    # WASAPI records its native channel layout; downmix below.
                    # Requesting one channel from a stereo endpoint can corrupt
                    # SoundCard's Windows capture data.
                    return max(1, max_in)
                device_name = str(info.get('name', '') or '')
                normalized_name = device_name.lower()
                is_virtual_mixer = 'voicemeeter' in normalized_name or 'vb-audio' in normalized_name

                if requested_channels == 1 and is_virtual_mixer and max_in >= 2:
                    print(f'[Audio] 检测到虚拟混音输入 {device_name}，将按 2 声道采集后在程序内转换为单声道')
                    return 2

                if max_in > 0:
                    return max(1, min(requested_channels, max_in))
                return requested_channels

            def _open_with(rate: int, frames_per_buffer: int, idx: Optional[int], channels: int):
                kwargs = dict(
                    format=pyaudio.paInt16,
                    channels=int(channels),
                    rate=int(rate),
                    input=True,
                    frames_per_buffer=int(frames_per_buffer),
                )
                if idx is not None:
                    kwargs['input_device_index'] = int(idx)
                return state.mic.open(**kwargs)

            def _get_device_default_rate(info: Optional[dict]) -> Optional[int]:
                try:
                    return round(float(info.get('defaultSampleRate'))) if info else None
                except (TypeError, ValueError, OverflowError):
                    return None

            def _init_debug_audio_recorders(in_rate: int, out_rate: int):
                if state.debug_pre_audio_recorder is not None:
                    state.debug_pre_audio_recorder.close()
                    state.debug_pre_audio_recorder = None

                if state.debug_audio_recorder is not None:
                    state.debug_audio_recorder.close()
                    state.debug_audio_recorder = None

                output_dir = getattr(config, 'DEBUG_AUDIO_OUTPUT_DIR', 'debug_audio')

                if getattr(config, 'SAVE_PRE_RESAMPLE_AUDIO', False):
                    try:
                        state.debug_pre_audio_recorder = WaveDebugRecorder(
                            output_dir=output_dir,
                            input_rate=in_rate,
                            sample_rate=in_rate,
                            channels=int(state.capture_channels),
                            sample_width=2,
                            file_prefix='pre_resample',
                        )
                        print(f'[Audio] 正在录制重采样前的音频: {state.debug_pre_audio_recorder.file_path}')
                    except Exception as e:
                        state.debug_pre_audio_recorder = None
                        print(f'[Audio] 无法初始化重采样前调试录音: {e}')

                if getattr(config, 'SAVE_POST_RESAMPLE_AUDIO', False):
                    try:
                        state.debug_audio_recorder = WaveDebugRecorder(
                            output_dir=output_dir,
                            input_rate=in_rate,
                            sample_rate=out_rate,
                            channels=target_channels,
                            sample_width=2,
                            file_prefix='post_resample',
                        )
                        print(f'[Audio] 正在录制重采样后的音频: {state.debug_audio_recorder.file_path}')
                    except Exception as e:
                        state.debug_audio_recorder = None
                        print(f'[Audio] 无法初始化重采样后调试录音: {e}')

            dev_idx = int(device_index) if device_index is not None else None
            info = _get_device_info(dev_idx)
            prefer_native = bool(info and info.get('prefer_native_rate'))
            device_rate = _get_device_default_rate(info)
            native_rate = device_rate if device_rate and device_rate > 0 and device_rate != target_rate else None
            state.capture_channels = _resolve_capture_channels(info)

            def _open_at(rate: int):
                block_size = int(config.BLOCK_SIZE)
                resampler = None
                if rate != target_rate:
                    block_size = max(256, round(block_size * rate / target_rate))
                    resampler = AudioResampler(rate, target_rate, quality='HQ')
                stream = _open_with(rate, block_size, dev_idx, state.capture_channels)
                state.stream = stream
                state.input_sample_rate = rate
                state.input_block_size = block_size
                state.resampler = resampler

            first_rate = native_rate if prefer_native and native_rate else target_rate
            fallback_rate = target_rate if first_rate != target_rate else native_rate
            try:
                _open_at(first_rate)
            except Exception:
                if fallback_rate is None:
                    raise
                _open_at(fallback_rate)

            # Reopening for a device switch or hotplug starts with fresh DSP state.
            state.audio_processor = MicrophoneAudioProcessor(
                sample_rate=target_rate,
                auto_gain=getattr(config, 'MIC_AUTO_GAIN', True),
                gain_db=getattr(config, 'MIC_GAIN_DB', 0.0),
            )

            print(f'[Audio] 实际采集格式: {state.input_sample_rate}Hz / {state.capture_channels}ch / 16-bit')
            if state.capture_channels != target_channels:
                print(f'[Audio] 发送给识别器前将转换为: {target_rate}Hz / {target_channels}ch / 16-bit')

            _init_debug_audio_recorders(state.input_sample_rate, target_rate)
            state.capture_device_id = getattr(state.mic, 'device_id', device_index)
            return state.stream

    try:
        return await loop.run_in_executor(state.audio_executor, _init)
    except Exception:
        # Release a lease even when format negotiation/opening fails.
        await close_audio_stream(state)
        raise


async def close_audio_stream(state):
    """异步关闭音频流。"""
    loop = asyncio.get_event_loop()
    state.audio_closing = True

    def _close():
        with hold_portaudio("close_audio_stream"):
            if getattr(state, 'stream', None):
                try:
                    state.stream.stop_stream()
                except Exception:
                    logger.warning('Failed to stop microphone stream', exc_info=True)
                try:
                    state.stream.close()
                except Exception:
                    logger.warning('Failed to close microphone stream', exc_info=True)
            if getattr(state, 'mic', None):
                try:
                    audio_devices.release(state.mic)
                except Exception:
                    logger.warning('Failed to release microphone device', exc_info=True)
            for attr, stage in (('debug_pre_audio_recorder', '前'), ('debug_audio_recorder', '后')):
                recorder = getattr(state, attr, None)
                if recorder is not None:
                    try:
                        recorder.close()
                        print(f'[Audio] 重采样{stage}的音频已保存到: {recorder.file_path}')
                    except Exception:
                        logger.warning('Failed to close microphone debug recorder', exc_info=True)
                    finally:
                        setattr(state, attr, None)
            state.stream = None
            state.mic = None
            state.audio_processor = None
            state.resampler = None
            state.capture_device_id = None

    await loop.run_in_executor(state.audio_executor, _close)


async def maintain_audio_source(state, *, before_close=None):
    """Reopen only capture on endpoint changes; never restart the ASR service.

    Missing explicit endpoints remain selected and are retried once per second.
    Enumeration and recorder lifetime operations share the single audio worker.
    """
    now = time.monotonic()
    selection = _configured_mic()
    if selection == getattr(state, '_audio_selection', None) and (
        now < getattr(state, '_audio_next_device_check', 0.0)
        or (state.stream and not state._audio_hotplug_enabled)
    ):
        return bool(state.stream)
    state._audio_next_device_check = now + MIC_DEVICE_RETRY_SECONDS
    state._audio_selection = selection
    loop = asyncio.get_running_loop()

    def resolve():
        with hold_portaudio("resolve_audio_source"):
            return audio_devices.resolve(*selection)

    async def close_current():
        if state.stream and before_close is not None:
            await before_close()
        if state.stream or state.mic:
            await close_audio_stream(state)

    try:
        desired_id = await loop.run_in_executor(state.audio_executor, resolve)
        if state.stream and desired_id == getattr(state, 'capture_device_id', None):
            state._audio_device_error = None
            return True
    except Exception as exc:
        await close_current()
        return _report_audio_device_error(state, exc)

    await close_current()
    try:
        await init_audio_stream(state, selection)
    except Exception as exc:
        return _report_audio_device_error(state, exc)
    state._audio_device_error = None
    return True


def _report_audio_device_error(state, exc):
    message = str(exc)
    if message != getattr(state, '_audio_device_error', None):
        print(f'[Audio] 麦克风暂不可用，等待设备恢复: {message}')
    state._audio_device_error = message
    return False


async def read_audio_data(state):
    """异步读取音频数据。"""
    if state.audio_closing or not state.stream:
        return None

    loop = asyncio.get_event_loop()

    def _read():
        try:
            if state.audio_closing or state.stream is None:
                return None
            data = state.stream.read(state.input_block_size, exception_on_overflow=False)
            if not data:
                return None
            if not getattr(state, 'self_enabled', True):
                return b''
            if state.debug_pre_audio_recorder is not None:
                state.debug_pre_audio_recorder.write(data)

            capture_data = data
            if state.capture_channels != RECOGNIZER_CHANNELS:
                samples = np.frombuffer(data, dtype=np.int16)
                num_frames = len(samples) // int(state.capture_channels)
                if num_frames <= 0:
                    return b''
                frames = (
                    samples[: num_frames * int(state.capture_channels)]
                    .reshape(num_frames, int(state.capture_channels))
                    .astype(np.int32)
                )
                mono = np.rint(np.mean(frames, axis=1))
                mono = np.clip(mono, -32768, 32767).astype(np.int16)
                capture_data = mono.tobytes()

            processed_data = (
                state.resampler.resample(capture_data)
                if state.resampler is not None
                else capture_data
            )
            processor = getattr(state, 'audio_processor', None)
            if processor is not None:
                processor.configure(
                    auto_gain=getattr(config, 'MIC_AUTO_GAIN', True),
                    gain_db=getattr(config, 'MIC_GAIN_DB', 0.0),
                )
                processed_data = processor.process_pcm16(processed_data)
            if state.debug_audio_recorder is not None and processed_data:
                state.debug_audio_recorder.write(processed_data)
            return processed_data
        except Exception as e:
            print(f'Error reading audio data: {e}')
            return None

    return await loop.run_in_executor(state.audio_executor, _read)


async def send_audio_frame_async(state, recognizer, data: bytes, *, generation=None):
    """异步发送音频帧。"""
    global _last_send_fail_log_at, _send_fail_count_since_log
    loop = asyncio.get_event_loop()
    state.ensure_asr_send_executor()

    def send():
        if generation is None or (
            getattr(state, 'self_enabled', True)
            and state.recognition_active
            and generation == getattr(state, 'audio_send_generation', 0)
        ):
            recognizer.send_audio_frame(data)

    try:
        await loop.run_in_executor(state.asr_send_executor, send)
    except Exception as exc:
        # 发送失败不中断采集，但必须留下可观测信号（原 except: pass 完全吞掉，
        # 连接死亡后无任何提示）
        _send_fail_count_since_log += 1
        now = time.monotonic()
        if now - _last_send_fail_log_at >= _SEND_FAIL_LOG_INTERVAL_SECONDS:
            _last_send_fail_log_at = now
            logger.warning(
                '[Audio] ASR 发送音频帧失败（自上次日志以来 %d 次）: %r',
                _send_fail_count_since_log,
                exc,
            )
            _send_fail_count_since_log = 0


def _asr_send_queue_maxsize() -> int:
    sample_rate = max(1, int(getattr(config, 'SAMPLE_RATE', 16000) or 16000))
    block_size = max(1, int(getattr(config, 'BLOCK_SIZE', 1600) or 1600))
    block_seconds = block_size / sample_rate
    return max(ASR_SEND_QUEUE_MIN_FRAMES, int(ASR_SEND_QUEUE_SECONDS / block_seconds))


def _drop_oldest_queue_item(queue: asyncio.Queue) -> None:
    try:
        queue.get_nowait()
        queue.task_done()
    except asyncio.QueueEmpty:
        pass


def _drain_send_queue(queue: asyncio.Queue) -> int:
    """非阻塞排空发送队列，返回丢弃的条目数。

    send_queue.join() 超时后的降级路径：丢弃尚未发出的余量，让调用方得以
    继续推进，而不是永久等待。
    """
    dropped = 0
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return dropped
        dropped += 1
        try:
            queue.task_done()
        except ValueError:
            pass


class GatePreBuffer:
    """采集侧门控的滚动音频预缓冲。

    门控在静音期会丢弃音频帧，导致开口瞬间的前段语音丢失；本缓冲持续保留
    最近一段时间（字节上限）的音频帧，检测到开口时由调用方整体 flush 补发，
    避免漏掉句首。
    """

    def __init__(self, cap_bytes: int) -> None:
        self._cap_bytes = max(0, int(cap_bytes))
        self._frames: "collections.deque[bytes]" = collections.deque()
        self._total_bytes = 0

    def push(self, frame: bytes) -> None:
        if self._cap_bytes <= 0 or not frame:
            return
        self._frames.append(frame)
        self._total_bytes += len(frame)
        while self._total_bytes > self._cap_bytes and len(self._frames) > 1:
            self._total_bytes -= len(self._frames.popleft())

    def flush(self) -> list:
        if not self._frames:
            return []
        frames = list(self._frames)
        self.clear()
        return frames

    def clear(self) -> None:
        self._frames.clear()
        self._total_bytes = 0

    def __len__(self) -> int:
        return len(self._frames)

    def __bool__(self) -> bool:
        return bool(self._frames)


async def audio_capture_task(state, recognizer=None):
    """异步音频捕获任务。"""
    print('Starting audio capture...')
    send_queue: asyncio.Queue = asyncio.Queue(maxsize=_asr_send_queue_maxsize())
    last_queue_warning_at = 0.0

    async def _sender_worker():
        while True:
            generation, payload = await send_queue.get()
            try:
                await _send_queue_payload(state, recognizer or state.recognition_instance, generation, payload)
            except Exception as exc:
                # 发送异常不得杀死 worker：一旦 worker 死亡，队列的 join()
                # 将永远无法完成，等待排空的调用方会被永久卡死
                logger.warning('[Audio] ASR 发送 worker 处理帧失败（跳过该帧）: %r', exc)
            finally:
                send_queue.task_done()

    sender_task = asyncio.create_task(_sender_worker())

    # VAD 侧路 chunk 大小（Silero 16kHz 固定）
    _vad_chunk_samples = 512
    _vad_chunk_count = 0
    _vad_last_diag_at = 0.0
    _vad_diag_interval = 5.0
    _vad_verbose = bool(getattr(config, 'ENABLE_VAD_GATING_VERBOSE', False))
    # 本地门控停止转发真实静音后，补发服务端判停所需的合成静音。
    # DashScope Recognition 后端需要完整判停窗口；其他后端仅保留安全余量。
    vad_backend = state.current_asr_backend
    _vad_end_burst = _make_silence_burst(_vad_gate_tail_seconds(vad_backend), config.SAMPLE_RATE)
    # DashScope Recognition 的本地 VAD 断句直接复用游戏内闭麦已验证的
    # pause/stop -> resume/start 生命周期，不再依赖服务端接受突发合成静音。
    _vad_rolls_recognition_session = (
        vad_backend in DASHSCOPE_SERVER_VAD_BACKENDS
    )
    _vad_recognition_paused = False
    # 防止切换后端或一次短促误触发时，结束一个尚未送入真实音频的
    # Recognition task；DashScope 会对此返回 EmptyAudio。
    _vad_recognition_has_audio = False
    # 门控预缓冲：静音期门控丢弃的音频先滚动保留，开口瞬间整体补发给 ASR，
    # 避免漏掉句首（时长由 config.VAD_PRE_SPEECH_DURATION 统一控制）
    _vad_pre_buffer_seconds = max(
        0.0, float(getattr(config, 'VAD_PRE_SPEECH_DURATION', 0.5) or 0.0)
    )
    _vad_pre_buffer = GatePreBuffer(
        int(_vad_pre_buffer_seconds * int(getattr(config, 'SAMPLE_RATE', 16000) or 16000) * 2)
    )
    # 会话代次（开麦/闭麦/切后端都会 bump）：变化时清空预缓冲，
    # 防止把上一次会话残留的音频补发给新会话
    _vad_pre_generation = getattr(state, 'audio_send_generation', 0)
    # DashScope 系会话翻转（pause/resume 含 WS 握手与结束 RTT）若在采集主循环内
    # await，会停在读帧上导致 PyAudio 缓冲溢出丢语音。改为：主循环只登记翻转动作并
    # 立即继续读帧，由后台任务串行执行；翻转期间本该补发给新会话的语音帧先暂存在
    # _vad_resume_hold，确保句首不丢。
    _vad_flip_actions = collections.deque()  # [(generation, 'pause'|'resume'), ...]
    _vad_flip_wake = asyncio.Event()
    _vad_flip_stopping = False
    _vad_resume_hold = collections.deque(maxlen=_asr_send_queue_maxsize())
    # resume 已登记（含失败重试期间）：门控帧统一路由到 hold 形成单一时间序流。
    # 若维持双流（pre_buffer 与 hold 并行累积），重试间隙中低于阈值的帧会落入
    # pre_buffer，与更旧的 hold 帧交错，下次 flush 按「pre 在前、hold 在后」拼接时
    # 必然乱序；单一流从根上消除交错可能。
    _vad_resume_pending = False
    _last_hold_overflow_log_at = 0.0

    def _enqueue_send(generation: int, payload) -> None:
        try:
            send_queue.put_nowait((generation, payload))
        except asyncio.QueueFull:
            _drop_oldest_queue_item(send_queue)
            send_queue.put_nowait((generation, payload))

    def _vad_flush_buffered_speech(generation: int) -> None:
        """把门控期间扣留的起声音频整体补发，保证服务端收到句首。"""
        nonlocal _vad_recognition_has_audio
        frames = _vad_pre_buffer.flush()
        frames.extend(_vad_resume_hold)
        _vad_resume_hold.clear()
        if frames:
            _vad_recognition_has_audio = True
            for frame in frames:
                _enqueue_send(generation, frame)
            if _vad_verbose:
                print(
                    f'[VAD] 预缓冲补发 {len(frames)} 帧'
                    f'（约 {_vad_pre_buffer_seconds:.1f}s）'
                )

    def _flip_generation_current(generation: int) -> bool:
        """翻转动作登记时的会话代次是否仍然有效（防跨会话执行）。"""
        return (
            getattr(state, 'self_enabled', True)
            and state.recognition_active
            and generation == getattr(state, 'audio_send_generation', 0)
        )

    def _clear_vad_buffers():
        nonlocal _vad_resume_pending
        _vad_pre_buffer.clear()
        _vad_resume_hold.clear()
        _vad_flip_actions.clear()
        _vad_resume_pending = False

    async def _reset_capture_source():
        nonlocal _vad_pre_generation, _vad_recognition_paused, _vad_recognition_has_audio
        # A resume already in flight must not release buffered audio from the old source.
        _clear_vad_buffers()
        _drain_send_queue(send_queue)
        async with state.self_asr_control:
            same_session = _flip_generation_current(_vad_pre_generation)
            finalize = same_session and _vad_recognition_has_audio
            _vad_recognition_paused = same_session and _vad_recognition_paused
            _vad_pre_generation = state.bump_audio_send_generation()
            _drain_send_queue(send_queue)
            _vad_recognition_has_audio = False
            state._vad_pending_samples = None
            state._vad_was_speaking = False
            if state.vad_processor is not None:
                state.vad_processor.reset()
            if finalize and _vad_rolls_recognition_session:
                # Finish the utterance after any in-flight send. The first
                # eligible audio on the new source must pass through resume.
                _vad_recognition_paused = True
                await _run_recognizer_control_async(
                    state, recognizer or state.recognition_instance, 'pause', generation=_vad_pre_generation,
                )

    async def _vad_pause_flip(generation: int) -> None:
        """下降沿翻转：排空发送队列（带超时）后结束当前 Recognition 会话。"""
        nonlocal _vad_recognition_paused, _vad_recognition_has_audio, _vad_resume_pending
        if not _vad_recognition_has_audio:
            # 登记后前序动作已重置会话：没有待结束的音频
            return
        # pause/stop 会等待 SDK 内部音频队列排空并完成当前 task，
        # 行为与游戏内闭麦一致，可确定触发最终识别结果。
        try:
            await asyncio.wait_for(
                send_queue.join(),
                timeout=SEND_QUEUE_JOIN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            if not _flip_generation_current(generation):
                return
            # 排空超时（发送阻塞在半死连接上）：丢弃余量继续，
            # 避免无限等待卡死翻转任务
            dropped = _drain_send_queue(send_queue)
            print(
                f'[VAD] ASR 发送队列 '
                f'{SEND_QUEUE_JOIN_TIMEOUT_SECONDS:.0f}s 未排空，'
                f'丢弃余量 {dropped} 项后继续结束会话'
            )
        async with state.self_asr_control:
            if not _flip_generation_current(generation):
                return
            paused = await _run_recognizer_control_async(
                state, recognizer or state.recognition_instance, 'pause', generation=generation,
            )
            if not _flip_generation_current(generation):
                return
            _vad_recognition_paused = paused
            if paused:
                _vad_recognition_has_audio = False
            else:
                if _vad_end_burst.total_bytes:
                    _enqueue_send(generation, _vad_end_burst)
                if _vad_resume_pending:
                    _vad_resume_pending = False
                    _vad_flush_buffered_speech(generation)

    async def _vad_resume_flip(generation: int) -> None:
        """上升沿翻转：恢复会话并补发起声预缓冲与暂存帧。"""
        nonlocal _vad_recognition_paused, _vad_recognition_has_audio, _vad_resume_pending
        async with state.self_asr_control:
            if not _vad_recognition_paused or not _flip_generation_current(generation):
                return
            resumed = await _run_recognizer_control_async(
                state, recognizer or state.recognition_instance, 'resume', generation=generation,
            )
            if not _flip_generation_current(generation):
                return
            if not resumed:
                # Keep buffered speech in order while waiting for another resume attempt.
                if state.vad_enabled and state.vad_processor is not None:
                    state.vad_processor.reset()
                else:
                    _vad_resume_pending = False
                state._vad_was_speaking = False
                return
            _vad_recognition_paused = False
            _vad_recognition_has_audio = False
            _vad_resume_pending = False
            print('[VAD] ▶ DashScope Recognition 新会话已开始')
            _vad_flush_buffered_speech(generation)

    async def _vad_session_flip_loop() -> None:
        """串行执行 DashScope 系会话翻转，不阻塞采集主循环。"""
        while True:
            await _vad_flip_wake.wait()
            _vad_flip_wake.clear()
            while _vad_flip_actions:
                generation, action = _vad_flip_actions.popleft()
                if not _flip_generation_current(generation):
                    continue
                try:
                    if action == 'pause':
                        await _vad_pause_flip(generation)
                    else:
                        await _vad_resume_flip(generation)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning('[VAD] 会话翻转动作 %s 失败: %r', action, exc)
            if _vad_flip_stopping:
                return

    flip_task = asyncio.create_task(_vad_session_flip_loop())

    # 一次性报告采集侧 VAD 门控状态。
    # 注意：这里的门控只服务于在线 API（静音时暂停发送以省流），本地识别需要连续音频供
    # 识别器内部 VAD 分段，因此本地后端下采集侧本就不门控，不再重复输出，避免被误读成
    # 「VAD 没开」。
    if state.vad_enabled and state.vad_processor is not None:
        print(f'[VAD] capture loop 已激活，等待语音...（起声预缓冲 {_vad_pre_buffer_seconds:.1f}s）')
    elif state.current_asr_backend != 'local':
        print(
            f'[VAD] capture loop — 在线 API 发送门控未启用 '
            f'(enabled={state.vad_enabled}, proc={state.vad_processor is not None})'
        )

    try:
        while not state.stop_event.is_set():
            state.mic_device_changed.clear()
            if not await maintain_audio_source(state, before_close=_reset_capture_source):
                delay = max(0.0, state._audio_next_device_check - time.monotonic())
                try:
                    await asyncio.wait_for(state.mic_device_changed.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
                continue
            # 始终读取音频数据,避免缓冲区积压
            read_generation = getattr(state, 'audio_send_generation', 0)
            read_selection = _configured_mic()
            if read_selection != state._audio_selection:
                continue
            data = await read_audio_data(state)
            if data is None:
                await _reset_capture_source()
                await close_audio_stream(state)
                state._audio_next_device_check = time.monotonic() + MIC_DEVICE_RETRY_SECONDS
                continue
            if read_selection != _configured_mic():
                continue
            # 会话代次变化（开麦/闭麦/切后端）：清空预缓冲，避免跨会话补发旧音频
            _generation = getattr(state, 'audio_send_generation', 0)
            if _generation != _vad_pre_generation:
                _vad_pre_generation = _generation
                _clear_vad_buffers()
                _vad_recognition_paused = False
                _vad_recognition_has_audio = False
                if not getattr(state, 'self_enabled', True):
                    _drain_send_queue(send_queue)
                    resampler = state.resampler
                    if resampler is not None:
                        resampler.reset()
            if vad_backend != state.current_asr_backend:
                vad_backend = state.current_asr_backend
                _vad_rolls_recognition_session = vad_backend in DASHSCOPE_SERVER_VAD_BACKENDS
                _vad_end_burst = _make_silence_burst(_vad_gate_tail_seconds(vad_backend), config.SAMPLE_RATE)

            if not data or not getattr(state, 'self_enabled', True) or read_generation != _generation:
                await asyncio.sleep(0.001)
                continue

            # ── VAD 侧路分析（不阻塞主通道，且仅在识别激活时进行） ──
            if state.recognition_active and state.vad_enabled and state.vad_processor is not None:
                try:
                    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    pending = state._vad_pending_samples
                    if pending is not None and len(pending) > 0:
                        samples = np.concatenate([pending, samples])
                    offset = 0
                    while offset + _vad_chunk_samples <= len(samples):
                        chunk = samples[offset:offset + _vad_chunk_samples]
                        state.vad_processor.process_chunk(chunk)
                        offset += _vad_chunk_samples
                        _vad_chunk_count += 1
                        # 检测 VAD 内部状态变化
                        is_speaking = state.vad_processor.is_speaking
                        if is_speaking and getattr(state.vad_processor, '_silence_counter', 0) == 0:
                            mark_speech = getattr(state, 'mark_eligible_speech', None)
                            if callable(mark_speech):
                                mark_speech()
                        if is_speaking != state._vad_was_speaking:
                            state._vad_was_speaking = is_speaking
                            conf = state.vad_processor.last_confidence
                            if is_speaking:
                                if _vad_rolls_recognition_session and _vad_recognition_paused:
                                    # resume（含 WS 重握手 RTT）交由后台翻转任务串行执行，
                                    # 主循环继续读帧；起声瞬间先把预缓冲（更老）并入
                                    # hold，之后门控帧统一进入 hold，形成单一时间序流，
                                    # resume 完成后统一补发，确保句首不丢且不乱序
                                    _vad_resume_hold.extend(_vad_pre_buffer.flush())
                                    _vad_resume_pending = True
                                    _vad_flip_actions.append((_generation, 'resume'))
                                    _vad_flip_wake.set()
                                else:
                                    # 开口瞬间：把门控期间扣留的预缓冲音频整体补发，
                                    # 保证服务端收到句首（当前帧随后由发送块正常入队，不重复）
                                    _vad_flush_buffered_speech(_generation)
                                print(f'[VAD] ▶ SPEECH 开始 (chunk=#{_vad_chunk_count}, 置信度={conf:.3f})')
                            else:
                                if _vad_rolls_recognition_session:
                                    if _vad_recognition_has_audio:
                                        # 立即停止发送（保持门控语义）；join+pause
                                        # （含 end_session RTT）交由后台翻转任务执行，
                                        # 主循环继续读帧，避免 PyAudio 缓冲溢出丢语音
                                        _vad_recognition_paused = True
                                        _vad_flip_actions.append((_generation, 'pause'))
                                        _vad_flip_wake.set()
                                    else:
                                        print('[VAD] 跳过未送入音频的 DashScope task 结束，避免 EmptyAudio')
                                elif _vad_end_burst.total_bytes:
                                    # 其他在线后端维持原有的合成静音余量。
                                    await send_queue.put((_generation, _vad_end_burst))
                                print(f'[VAD] ■ SILENCE (chunk=#{_vad_chunk_count}, 置信度={conf:.3f})')
                        # 定期诊断（仅在 verbose 模式下显示）
                        if _vad_verbose:
                            now = time.monotonic()
                            if now - _vad_last_diag_at > _vad_diag_interval:
                                _vad_last_diag_at = now
                                conf = state.vad_processor.last_confidence
                                label = 'SPEECH' if is_speaking else 'SILENCE'
                                print(f'[VAD] diag: chunks={_vad_chunk_count}, state={label}, conf={conf:.3f}')
                    # 保留不足一个 chunk 的剩余帧
                    state._vad_pending_samples = np.array(
                        samples[offset:], dtype=np.float32, copy=True
                    )
                except Exception:
                    # VAD 错误不应中断音频流；verbose 下直接打印堆栈。
                    # 不依赖诊断节流变量，避免异常处理路径本身再出错冲垮整个采集任务。
                    if _vad_verbose:
                        import traceback
                        print('[VAD] ⚠ 处理异常（静默）')
                        traceback.print_exc()

            # 只有在识别激活时才发送音频数据,否则丢弃
            # VAD 门控：静音时不发送音频到 ASR（省流），说话时正常发送；
            # 说话结束瞬间的补发静音帧见上方 SPEECH→SILENCE 转换处理
            if state.recognition_active:
                _gating_active = state.vad_enabled and state.vad_processor is not None
                if not _gating_active and _vad_recognition_paused and not _vad_resume_pending:
                    _vad_resume_pending = True
                    _vad_flip_actions.append((_generation, 'resume'))
                    _vad_flip_wake.set()
                _should_send = not _vad_recognition_paused and (
                    not _gating_active or state.vad_processor.is_speaking
                )
                _hold_for_resume = (
                    _vad_recognition_paused
                    and (
                        _vad_resume_pending
                        or (_gating_active and state.vad_processor.is_speaking)
                    )
                )
                if _hold_for_resume:
                    # resume 翻转未完成：暂存当前帧（不进预缓冲，保持单一时间序流），
                    # resume 成功后由翻转任务统一补发，确保句首不丢
                    if (
                        _vad_resume_hold.maxlen is not None
                        and len(_vad_resume_hold) >= _vad_resume_hold.maxlen
                    ):
                        # 溢出丢最旧不再静默：留一条节流日志便于发现 resume 响应过慢
                        now = time.monotonic()
                        if now - _last_hold_overflow_log_at > 5.0:
                            _last_hold_overflow_log_at = now
                            print(
                                '[VAD] resume 暂存缓冲已满，丢弃最旧语音帧'
                                '（resume 响应过慢）'
                            )
                    _vad_resume_hold.append(data)
                else:
                    if _gating_active:
                        # 门控激活时每帧都进预缓冲（说话中也持续滚动），
                        # 供下一次开口时补发句首
                        _vad_pre_buffer.push(data)
                    if _should_send:
                        item = (getattr(state, 'audio_send_generation', 0), data)
                        try:
                            send_queue.put_nowait(item)
                        except asyncio.QueueFull:
                            _drop_oldest_queue_item(send_queue)
                            send_queue.put_nowait(item)
                            now = time.monotonic()
                            if now - last_queue_warning_at > 5.0:
                                print('[Audio] ASR发送队列已满，丢弃最旧音频帧以保持实时采集')
                                last_queue_warning_at = now
                        if _vad_rolls_recognition_session:
                            _vad_recognition_has_audio = True
                    elif _vad_verbose:
                        state._vad_drop_count += 1
                        if state._vad_drop_count == 1 or state._vad_drop_count % 100 == 0:
                            is_sp = state.vad_processor.is_speaking if state.vad_processor else 'N/A'
                            print(f'[VAD-gate] 丢弃音频帧 (累计={state._vad_drop_count}, is_speaking={is_sp})')
            elif not send_queue.empty():
                while not send_queue.empty():
                    _drop_oldest_queue_item(send_queue)

            await asyncio.sleep(0.001)  # 避免阻塞事件循环
    except asyncio.CancelledError:
        print('Audio capture task cancelled.')
    except Exception as e:
        print(f'Audio capture error: {e}')
    finally:
        # 通知翻转任务收尾：让它把已登记的动作执行完（有限等待），
        # 避免采集停止时残留半完成的会话状态；超时则强制取消
        _vad_flip_stopping = True
        _vad_flip_wake.set()
        sender_task.cancel()
        try:
            await asyncio.wait_for(flip_task, timeout=0.5)
        except asyncio.TimeoutError:
            flip_task.cancel()
            try:
                await flip_task
            except (asyncio.CancelledError, Exception):
                pass
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            flip_task.cancel()
            logger.warning('[VAD] 会话翻转任务异常退出: %r', exc)
        try:
            await sender_task
        except asyncio.CancelledError:
            pass
        print('Audio capture stopped.')
