"""
翻译他人管线：VRChat.exe 进程音频 → VAD → ASR → 说话人 A-Z → LLM → 悬浮窗。
与自我翻译并行，不发送 OSC。
"""
from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
import uuid
from typing import Optional

import numpy as np

import config
from app_state import get_smart_selector
from speaker_id import SpeakerRegistry
from speech_recognizers.base_speech_recognizer import (
    RecognitionEvent,
    SpeechRecognitionCallback,
)
from hot_words_manager import HotWordsManager
from speech_recognizers.recognizer_factory import (
    asr_auth_error_hint, asr_credential_id, create_recognizer, validate_asr_model,
)
from speech_recognizers.session_switch import SessionCallback, retire_recognizer, suspend_recognizer_for_standby
from streaming_translation import translate_with_backend
from text_processor import (
    canonicalize_output_language,
    normalize_lang_code,
)

logger = logging.getLogger(__name__)


def _is_session_close_race(message: str) -> bool:
    text = message.lower()
    return (
        "unexpected websocket close" in text
        or "unexpectedmessagereceived" in text
        or "connection unexpected closed" in text
    )


def _refresh_dashscope_task_id(recognizer) -> None:
    """每次重开都用新 task id。复用已结束的 id 时，服务端会直接关掉 websocket。"""
    recognizer = getattr(recognizer, "_recognizer", recognizer)
    recognition = getattr(recognizer, "_recognition", None)
    if recognition is None:
        return
    recognition.last_request_id = uuid.uuid4().hex
    recognition.request_id_confirmed = False


def others_target_language() -> str:
    """他人悬浮窗译文语言：优先用独立填写项，留空则跟随自我目标语言。"""
    requested = canonicalize_output_language(
        getattr(config, "OTHERS_TARGET_LANGUAGE", None)
    )
    if requested:
        return requested
    fallback = canonicalize_output_language(
        getattr(config, "TARGET_LANGUAGE", None)
    )
    return fallback or "zh-CN"


def others_context_prefix(target_lang: str) -> str:
    return (
        "You are translating other VRChat players' speech for the local user to read. "
        f"Translate into {target_lang} only. Do not use any other output language. "
        "Preserve meaning and tone. Output ONLY the translation text with no quotes, "
        "labels, speaker tags, or explanations."
    )


def resolve_others_asr():
    self_model, others_model = config.selected_asr_models()
    return config.resolve_asr_model(others_model or self_model)


def _load_others_asr_vocab(backend: str, local_engine, state) -> tuple[Optional[str], Optional[str], Optional[list]]:
    """与自我同一套 HotWordsManager：即时 vocabulary / vocabulary_id / 语料文本。"""
    vocabulary_id = None
    corpus_text = None
    hot_word_entries = None
    if not getattr(config, "ENABLE_HOT_WORDS", True):
        print("[Others/热词] 已关闭（ENABLE_HOT_WORDS=False）")
        return vocabulary_id, corpus_text, hot_word_entries
    if backend not in {"qwen", "qwen_audio3", "dashscope", "local"}:
        print(f"[Others/热词] 后端 {backend} 不使用热词")
        return vocabulary_id, corpus_text, hot_word_entries
    try:
        manager = HotWordsManager(
            api_key=str(getattr(config, "DASHSCOPE_API_KEY", "") or "").strip()
        )
        manager.load_all_hot_words()
        entries = [e for e in manager.get_hot_words() if e.get("text")]
        words = [e.get("text") for e in entries if e.get("text")]
        if not words:
            print("[Others/热词] 未加载到热词条目")
            return vocabulary_id, corpus_text, hot_word_entries
        if backend in {"qwen", "qwen_audio3"}:
            corpus_text = "\n".join(words)
        if backend == "qwen_audio3":
            hot_word_entries = entries
            print(f"[Others/热词] Qwen-Audio-3 即时热词 {len(hot_word_entries)} 条，语料已注入上下文")
        elif backend == "qwen":
            print(f"[Others/热词] Qwen 语料 {len(words)} 条")
        elif backend == "local":
            if local_engine == "qwen3-asr":
                corpus_text = "\n".join(words)
                print(f"[Others/热词] 本地 Qwen3-ASR 语料 {len(words)} 条")
            else:
                print(
                    f"[Others/热词] 已加载 {len(words)} 条；本地引擎 {local_engine} 不使用语料注入"
                )
        else:
            existing = getattr(state, "vocabulary_id", None)
            if existing:
                vocabulary_id = existing
                print(f"[Others/热词] 复用自我 DashScope 热词表 {vocabulary_id}")
            else:
                vocabulary_id = manager.create_vocabulary(target_model="fun-asr-realtime")
                print(f"[Others/热词] 热词表创建成功，ID: {vocabulary_id}")
    except Exception as exc:
        print(f"[Others/热词] 初始化失败，将不使用热词: {exc}")
        return None, None, None
    return vocabulary_id, corpus_text, hot_word_entries


_OTHERS_DETECTOR = None


def _others_language_detector():
    """他人可能说任何语言，用 fast-langdetect（176 种语言）；加载失败退回自我的检测器。"""
    global _OTHERS_DETECTOR
    if _OTHERS_DETECTOR is None:
        try:
            from language_detectors.fasttext_detector import FasttextDetector
            _OTHERS_DETECTOR = FasttextDetector()
        except Exception as exc:
            print(f"[Others] 多语言检测器加载失败，改用自我的检测器: {exc}")
            _OTHERS_DETECTOR = False
    return _OTHERS_DETECTOR or None


def format_others_line(speaker: str, original: str, lang: str, translated: str) -> str:
    lang_tag = (lang or "und").strip() or "und"
    return f"{speaker}：{original}[{lang_tag}]\n{translated}"


def build_others_display(lines: list[dict]) -> str:
    blocks = []
    for item in lines:
        blocks.append(
            format_others_line(
                item.get("speaker", "?"),
                item.get("original", ""),
                item.get("lang", "und"),
                item.get("translated", ""),
            )
        )
    return "\n\n".join(blocks)


_MAX_PENDING_FINALS = 8


class OthersRecognitionCallback(SpeechRecognitionCallback):
    """他人语音识别回调：最终结果 → 说话人 → 翻译 → 悬浮窗。"""

    def __init__(self, state, speaker_registry: SpeakerRegistry):
        self.state = state
        self.speaker_registry = speaker_registry
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.session_alive = False
        self.utterance_seen = False
        self._last_partial = ""
        self._last_partial_log_at = 0.0
        # 翻译上一句时又来的终句排队处理（只留一个会把前面的覆盖掉）
        self._pending_finals = collections.deque(maxlen=_MAX_PENDING_FINALS)
        self._finals_lock = threading.Lock()
        self._finals_scheduled = False
        self._final_consumer = None
        self._finals_closed = False
        # Key 无效（401）时别每帧都重连（2026-10-11 真机每 0.3 秒一次），等一会儿再试，越等越久
        self.backend = ""
        self.auth_blocked_until = 0.0
        self._auth_backoff = 0.0

    def on_session_started(self) -> None:
        self.session_alive = True
        print("[Others/ASR] 会话已打开")

    def on_session_stopped(self) -> None:
        self.session_alive = False
        print("[Others/ASR] 会话已关闭（将自动重开）")

    def on_error(self, error: Exception) -> None:
        self.session_alive = False
        message = str(error)
        if _is_session_close_race(message):
            print("[Others/ASR] 断句时识别连接已关闭，已忽略")
            return
        hint = asr_auth_error_hint(message, self.backend)
        if hint:
            self._auth_backoff = min(60.0, max(5.0, self._auth_backoff * 2))
            self.auth_blocked_until = time.time() + self._auth_backoff
            print(f"[Others/ASR] 识别错误: {error}")
            print(f"[Others/ASR] {hint}（{int(self._auth_backoff)} 秒后再试）")
            return
        logger.warning("[Others/ASR] 识别错误: %s", error)
        print(f"[Others/ASR] 识别错误: {error}")

    def on_result(self, event: RecognitionEvent) -> None:
        generation = self.state.others_audio_generation
        if not self.state.others_enabled:
            return
        text = (event.text or "").strip()
        if not text:
            return
        self.utterance_seen = True
        self._auth_backoff = 0.0
        if not event.is_final:
            try:
                self.state.others_subtitles_state["ongoing"] = True
            except Exception:
                pass
            now = time.time()
            if text != self._last_partial and now - self._last_partial_log_at >= 1.0:
                self._last_partial = text
                self._last_partial_log_at = now
                print(f"[Others/ASR] 部分：{text}")
            return

        audio = getattr(self.state, "others_last_speech_audio", None)
        if audio is not None:
            max_samples = int(config.SAMPLE_RATE) * 3
            audio = np.asarray(audio).reshape(-1)[-max_samples:].copy()
        self._enqueue_final(text, audio, generation)

    def _enqueue_final(self, text, audio, generation):
        loop = self.loop
        if loop is None or not loop.is_running():
            return
        with self._finals_lock:
            if self._finals_closed or generation != self.state.others_audio_generation:
                return
            self._pending_finals.append((text, audio, generation))
            if not self._finals_scheduled:
                self._finals_scheduled = True
                try:
                    loop.call_soon_threadsafe(self._start_final_consumer)
                except RuntimeError:
                    self._pending_finals.clear()
                    self._finals_scheduled = False

    def _start_final_consumer(self):
        with self._finals_lock:
            if not self._finals_closed:
                self._final_consumer = asyncio.create_task(self._consume_finals())

    async def _consume_finals(self):
        while True:
            with self._finals_lock:
                if not self._pending_finals:
                    self._finals_scheduled = False
                    self._final_consumer = None
                    return
                final = self._pending_finals.popleft()
            try:
                await self._handle_final(*final)
            except Exception:
                logger.exception("[Others] 处理终句失败")

    def clear_finals(self):
        with self._finals_lock:
            self._pending_finals.clear()

    async def close(self):
        with self._finals_lock:
            self._finals_closed = True
            self._pending_finals.clear()
            consumer, self._final_consumer = self._final_consumer, None
        if consumer is not None:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)

    async def _handle_final(self, text: str, audio, generation) -> None:
        if generation != self.state.others_audio_generation or not self.state.others_enabled:
            return
        work = []
        t0 = time.perf_counter()
        try:
            lang = "und"
            detector = _others_language_detector() or getattr(self.state, "language_detector", None)
            if detector is not None:
                try:
                    info = detector.detect(text) or {}
                    raw = info.get("language") if isinstance(info, dict) else None
                    lang = normalize_lang_code(raw or "und")
                    if lang in ("auto", ""):
                        lang = "und"
                except Exception as exc:
                    logger.debug("[Others] 语言检测失败: %s", exc)

            try:
                if lang and lang != "und":
                    get_smart_selector().record_language(lang)
            except Exception:
                pass

            target_lang = others_target_language()
            same_lang = (
                lang not in ("und", "auto", "")
                and normalize_lang_code(lang) == normalize_lang_code(target_lang)
            )

            t_prep = time.perf_counter()
            self.state.append_others_subtitle(
                speaker="…",
                original=text,
                lang=lang,
                translated="",
            )

            loop = asyncio.get_running_loop()
            speaker_fut = loop.run_in_executor(self.state.executor, self.speaker_registry.assign, audio)
            work.append(speaker_fut)

            translated = text
            translator = getattr(self.state, "translator", None)
            if translator is not None and not same_lang:
                try:
                    src_lang = lang if lang != "und" else None

                    def _do_translate():
                        if generation != self.state.others_audio_generation or not self.state.others_enabled:
                            return None
                        return translate_with_backend(
                            translator,
                            text,
                            target_lang,
                            detected_source_language=src_lang,
                            source_language="auto",
                            context_prefix=others_context_prefix(target_lang),
                            record_history=False,
                            include_history=False,
                        )

                    translate_fut = loop.run_in_executor(self.state.executor, _do_translate)
                    work.append(translate_fut)
                    speaker, translated_raw = await asyncio.gather(
                        asyncio.shield(speaker_fut), asyncio.shield(translate_fut),
                    )
                    translated = (translated_raw or "").strip() or text
                except Exception as exc:
                    logger.warning("[Others] 翻译失败，回退原文: %s", exc)
                    print(f"[Others] 翻译失败，回退原文: {exc}")
                    speaker = await asyncio.shield(speaker_fut)
                    translated = text
            else:
                speaker = await asyncio.shield(speaker_fut)

            if generation != self.state.others_audio_generation or not self.state.others_enabled:
                return
            try:
                if self.state.translator is not None and hasattr(
                    self.state.translator, "add_external_speech"
                ):
                    self.state.translator.add_external_speech(text)
            except Exception:
                pass

            self.state.update_last_others_subtitle(
                speaker=speaker,
                lang=lang,
                translated=translated,
            )
            try:
                import plugin_manager
                plugin_manager.emit('others_result', {
                    'speaker': speaker, 'source': text, 'source_lang': lang,
                    'translation': translated, 'target_lang': target_lang,
                })
            except Exception:
                pass
            logger.info("[Others] %s：%s[%s] → %s", speaker, text, lang, translated)
            print(f"[Others] 识别：{speaker}：{text}[{lang}] → {target_lang}")
            print(f"[Others] 译文：{translated}")
            print(
                f"[耗时] 他人 语检 {int((t_prep - t0) * 1000)}ms "
                f"说话人+翻译 {int((time.perf_counter() - t_prep) * 1000)}ms"
            )
        except asyncio.CancelledError:
            await asyncio.gather(*work, return_exceptions=True)
            raise
        finally:
            if generation == self.state.others_audio_generation:
                self.state.others_subtitles_state["ongoing"] = False


async def others_translation_task(state) -> None:
    """Keep loopback capture warm while the ASR feed is gated."""
    from local_asr.model_manager import download_silero, is_silero_cached
    from local_asr.vad_processor import VADProcessor
    from process_audio_capture import ProcessLoopbackCapture
    from vrchat_detector import get_vrchat_pid

    speaker_registry = SpeakerRegistry(
        similarity_threshold=float(getattr(config, "OTHERS_SPEAKER_SIMILARITY", 0.75)),
        sample_rate=int(config.SAMPLE_RATE),
    )
    state.others_speaker_registry = speaker_registry
    state.others_capture_status = "waiting"
    state.others_capture_pid = None

    selection = resolve_others_asr()
    backend = selection[0]
    print(f"[Others/ASR] 后端={backend}")
    loop = asyncio.get_running_loop()
    callback = OthersRecognitionCallback(state, speaker_registry)
    callback.loop = loop
    callback.backend = backend
    session_callback = None
    recognizer = None
    capture = state.others_capture
    vad: Optional[VADProcessor] = None
    # 用 -1 作哨兵，避免 pid/current 同为 None 时跳过首次状态更新
    current_pid: Optional[int] = -1
    recognition_started = False
    feeding = False
    retire_task = None

    print("[Others] 翻译他人管线已启动（等待 VRChat.exe）")

    def build_recognizer(selection, *, active):
        backend, local_engine = selection
        validate_asr_model(backend, local_engine)
        session_callback = SessionCallback(callback, backend, active=active)
        vocabulary_id, corpus_text, hot_word_entries = _load_others_asr_vocab(backend, local_engine, state)
        others_silence_s = config.clamp_vad_silence_duration(
            float(getattr(config, "OTHERS_VAD_SILENCE_DURATION", 0.9))
        )
        extra_asr_kwargs = {}
        if backend == "qwen_audio3":
            corpus_text = None
            extra_asr_kwargs["speaker_language"] = "multi"
        recognizer = create_recognizer(
            backend=backend,
            local_engine=local_engine,
            callback=session_callback,
            sample_rate=config.SAMPLE_RATE,
            audio_format=config.FORMAT_PCM,
            source_language="auto",
            vocabulary_id=vocabulary_id,
            corpus_text=corpus_text,
            hot_words=hot_word_entries,
            enable_vad=config.ENABLE_VAD,
            vad_threshold=config.VAD_THRESHOLD,
            vad_silence_duration_ms=int(round(others_silence_s * 1000)),
            keepalive_interval=config.KEEPALIVE_INTERVAL,
            **extra_asr_kwargs,
        )
        return recognizer, session_callback

    def build_vad():
        if getattr(config, "VAD_ENABLED", True):
            try:
                if not is_silero_cached():
                    print("[Others/VAD] 正在下载 Silero ONNX...")
                    download_silero()
                others_threshold = float(getattr(config, "OTHERS_VAD_THRESHOLD", 0.45))
                others_min_speech = float(getattr(config, "OTHERS_VAD_MIN_SPEECH_DURATION", 0.6))
                others_silence = config.clamp_vad_silence_duration(
                    float(getattr(config, "OTHERS_VAD_SILENCE_DURATION", 0.9))
                )
                others_pre = float(getattr(config, "OTHERS_VAD_PRE_SPEECH_DURATION", 0.35))
                vad = VADProcessor(
                    sample_rate=config.SAMPLE_RATE,
                    threshold=others_threshold,
                    min_speech_duration=others_min_speech,
                    chunk_duration=512.0 / config.SAMPLE_RATE,
                    pre_speech_duration=others_pre,
                )
                vad.update_settings({
                    "vad_mode": getattr(config, "LOCAL_VAD_MODE", "silero"),
                    "vad_threshold": others_threshold,
                    "min_speech_duration": others_min_speech,
                    "silence_duration": others_silence,
                    "pre_speech_duration": others_pre,
                })
                print(
                    f"[Others/VAD] 已就绪（他人专用 阈值={others_threshold:.2f} "
                    f"最短={others_min_speech:.1f}s 静音={others_silence:.1f}s "
                    f"预缓冲={others_pre:.2f}s；自我仍用 LOCAL_VAD_*）"
                )
                return vad
            except Exception as exc:
                print(f"[Others/VAD] 初始化失败，将直通送 ASR: {exc}")
        return None

    try:
        recognizer, session_callback = await asyncio.to_thread(build_recognizer, selection, active=False)
        state.others_recognition_instance = recognizer
        state.others_asr_selection = selection
        state.others_asr_credential_id = asr_credential_id(backend)
        vad = await asyncio.to_thread(build_vad)

        pending = np.array([], dtype=np.float32)
        chunk_samples = 512 if config.SAMPLE_RATE == 16000 else 256
        last_pid_check = 0.0
        last_asr_send = 0.0
        last_energy_log = 0.0
        last_restart_at = 0.0
        vad_was_speaking = False
        long_cut_s = float(getattr(config, "OTHERS_LONG_SEGMENT_SECONDS", 6.0) or 0)
        long_cut_pause_s = float(getattr(config, "OTHERS_LONG_SEGMENT_PAUSE", 0.25) or 0)
        keepalive_silence = b"\x00" * (max(chunk_samples, 1600) * 2)
        async def prepare_replacement(selection, *, verify=True):
            replacement, next_session = await asyncio.to_thread(
                build_recognizer, selection, active=False,
            )
            try:
                if verify:
                    await asyncio.to_thread(next_session.start_and_wait, replacement)
            except BaseException:
                await retire_recognizer(state, replacement, executor=state.others_asr_executor)
                raise

            def install(started):
                nonlocal recognizer, session_callback, backend, recognition_started
                nonlocal pending, vad_was_speaking, last_restart_at, last_asr_send
                old = recognizer
                session_callback.deactivate()
                recognizer, session_callback = replacement, next_session
                backend = selection[0]
                callback.backend = backend
                callback.session_alive = False
                callback.utterance_seen = False
                callback.auth_blocked_until = callback._auth_backoff = 0.0
                callback._last_partial = ""
                callback._last_partial_log_at = 0.0
                state.others_audio_generation += 1
                callback.clear_finals()
                recognition_started = started
                pending = np.array([], dtype=np.float32)
                vad_was_speaking = False
                if vad is not None:
                    vad.reset()
                last_restart_at = 0.0
                last_asr_send = time.time()
                state.others_asr_selection = selection
                state.others_asr_credential_id = asr_credential_id(backend)
                state.others_recognition_instance = replacement
                state.others_last_speech_audio = None
                if started:
                    next_session.activate()
                return old

            return replacement, next_session, install

        state.prepare_others_asr = prepare_replacement

        async def _stop_recognizer() -> None:
            nonlocal recognition_started
            if recognizer is None or not recognition_started:
                return
            target = recognizer
            recognition_started = False
            try:
                await loop.run_in_executor(state.others_asr_executor, target.stop)
            except Exception:
                pass
            if target is recognizer:
                callback.session_alive = False

        def set_enabled(enabled):
            nonlocal feeding, recognition_started, pending, vad_was_speaking, last_restart_at, retire_task
            if feeding == enabled:
                return
            feeding = enabled
            state.others_audio_generation += 1
            if enabled:
                last_restart_at = 0.0
                return
            pending = np.array([], dtype=np.float32)
            vad_was_speaking = False
            if vad is not None:
                vad.reset()
            state.others_last_speech_audio = None
            session_callback.deactivate()
            callback.session_alive = False
            callback.clear_finals()
            target = recognizer
            recognition_started = False
            # This runs after any in-flight send/start, and before any new one.
            retire_task = loop.run_in_executor(
                state.others_asr_executor, suspend_recognizer_for_standby, target, backend,
            )
            retire_task.add_done_callback(_log_suspend_failure)

        def _log_suspend_failure(task):
            if not task.cancelled() and task.exception() is not None:
                logger.warning("[Others/ASR] 停止会话失败")

        state.set_others_asr_enabled = set_enabled
        state.others_warm = True
        set_enabled(state.others_enabled and not state.mode_status['others'].startswith('standby'))

        def can_feed(generation):
            return feeding and state.others_enabled and generation == state.others_audio_generation

        async def _start_recognizer(force: bool = False) -> bool:
            nonlocal recognition_started, last_asr_send, last_restart_at
            generation = state.others_audio_generation
            if recognizer is None or not can_feed(generation):
                return False
            now_start = time.time()
            if now_start < callback.auth_blocked_until:
                return False
            if not force and now_start - last_restart_at < 2.0:
                return False
            last_restart_at = now_start
            callback.utterance_seen = False
            target = recognizer
            _refresh_dashscope_task_id(target)

            def start():
                if not can_feed(generation):
                    return False
                target.start()
                return True

            try:
                started = await loop.run_in_executor(state.others_asr_executor, start)
                if not started or target is not recognizer or not can_feed(generation):
                    return False
                recognition_started = True
                session_callback.activate()
                last_asr_send = time.time()
                print("[Others/ASR] 识别会话已启动")
                return True
            except Exception as exc:
                if target is recognizer:
                    recognition_started = False
                    callback.session_alive = False
                logger.warning("[Others/ASR] 启动失败 (%s)", type(exc).__name__)
                return False

        async def _pause_for_endpoint() -> None:
            """本地 VAD 判停后立刻 pause，让 DashScope 马上出终句（与自我翻译同一策略）。"""
            nonlocal recognition_started
            if recognizer is None or not recognition_started or backend == "local":
                return
            target = recognizer
            generation = state.others_audio_generation
            # start() 在 websocket 收到 task-started 之前就返回。这时 stop
            # 会让 SDK 在握手中收到 CLOSE，并打出 UnexpectedMessageReceived。
            # 已经有识别文本就可以断句；否则最多再等一小段，让握手完成。
            deadline = time.time() + 1.2
            while not callback.utterance_seen and time.time() < deadline:
                if not recognition_started or target is not recognizer or not can_feed(generation):
                    return
                await asyncio.sleep(0.05)
            if target is not recognizer or not recognition_started or not can_feed(generation):
                return
            try:
                burst_ms = int(getattr(config, "OTHERS_VAD_END_BURST_MS", 200) or 0)
                if burst_ms > 0:
                    n_bytes = max(320, int(config.SAMPLE_RATE * burst_ms / 1000) * 2)
                    await _send_asr(b"\x00" * n_bytes)
                if target is not recognizer or not can_feed(generation):
                    return
                pause = getattr(target, "pause", None)
                if pause is not None:
                    await loop.run_in_executor(state.others_asr_executor, pause)
                else:
                    await _stop_recognizer()
                    return
                if target is recognizer:
                    recognition_started = False
                print("[Others/ASR] VAD 静音，已补尾音并结束当前会话以出终句")
            except Exception as exc:
                if _is_session_close_race(str(exc)):
                    print("[Others/ASR] 断句时识别连接已关闭，已忽略")
                else:
                    print(f"[Others/ASR] pause 失败: {exc}")
                if target is recognizer:
                    await _stop_recognizer()

        async def _send_asr(pcm_bytes: bytes) -> None:
            nonlocal last_asr_send
            generation = state.others_audio_generation
            if recognizer is None or not pcm_bytes or not can_feed(generation):
                return
            if not recognition_started:
                ok = await _start_recognizer(force=True)
                if not ok:
                    return
            target = recognizer

            def send():
                if can_feed(generation) and target is recognizer:
                    target.send_audio_frame(pcm_bytes)

            try:
                await loop.run_in_executor(state.others_asr_executor, send)
                last_asr_send = time.time()
            except Exception as exc:
                print(f"[Others/ASR] 发送失败，将重开会话: {exc}")
                if target is recognizer:
                    await _stop_recognizer()

        while not state.stop_event.is_set():
            now = time.time()
            if now - last_pid_check > 2.0:
                last_pid_check = now
                pid = await asyncio.to_thread(get_vrchat_pid)
                if pid != current_pid:
                    try:
                        if capture is not None:
                            await asyncio.to_thread(capture.stop)
                        await _stop_recognizer()

                        current_pid = pid
                        state.others_capture_pid = pid
                        if pid is None:
                            state.others_capture_status = "waiting_vrchat"
                            continue

                        if capture is None:
                            capture = ProcessLoopbackCapture(target_sample_rate=config.SAMPLE_RATE)
                            state.others_capture = capture
                        await asyncio.to_thread(capture.start, pid)
                        state.others_capture_status = "capturing"
                        print(f"[Others] 已挂接 VRChat.exe PID={pid}")
                    except Exception as exc:
                        state.others_capture_status = f"error: {exc}"
                        print(f"[Others] 挂接失败: {exc}")
                        current_pid = -1
                        # 退避，避免挂接失败时刷屏
                        await asyncio.sleep(8.0)
                        continue

            if capture is None or not capture.active:
                await asyncio.sleep(0.2)
                continue

            # 说话中才保活；静音应 pause 出终句，不要继续灌静音把会话拖到 23s
            if vad is None and backend != "local" and recognition_started and now - last_asr_send > 5.0:
                await _send_asr(keepalive_silence)

            frame_target = recognizer
            frame_generation = state.others_audio_generation
            pcm = await loop.run_in_executor(None, capture.read, 0.15)
            if not pcm or frame_target is not recognizer or not can_feed(frame_generation):
                continue

            samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            if now - last_energy_log > 5.0:
                last_energy_log = now
                rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
                print(
                    f"[Others/Capture] rms={rms:.4f} bytes={len(pcm)} "
                    f"session={'on' if callback.session_alive else 'off'}"
                )

            if vad is None:
                await _send_asr(pcm)
                continue

            if backend == "local":
                await _send_asr(pcm)
            pending = np.concatenate([pending, samples])
            while frame_target is recognizer and can_feed(frame_generation) and pending.size >= chunk_samples:
                chunk = pending[:chunk_samples]
                pending = pending[chunk_samples:]
                segment = vad.process_chunk(chunk)

                # 长句切分：连着说很久时，不等满静音时长，在短停顿处就切开出一句
                if (
                    segment is None
                    and long_cut_s > 0
                    and vad.is_speaking
                    and vad.speech_seconds >= long_cut_s
                    and vad.silence_seconds >= long_cut_pause_s
                ):
                    print(f"[Others/VAD] 长句在停顿处切开（{vad.speech_seconds:.1f}s）")
                    segment = vad.force_flush()

                # 先存这一段的音频再 pause：终句在 pause 期间就回来了，说话人要用这一段
                if segment is not None:
                    state.others_last_speech_audio = segment.astype(np.float32, copy=False)

                if vad.is_speaking != vad_was_speaking:
                    vad_was_speaking = bool(vad.is_speaking)
                    conf = float(getattr(vad, "last_confidence", 0.0) or 0.0)
                    if vad_was_speaking:
                        print(f"[Others/VAD] SPEECH 开始 (conf={conf:.3f})")
                        if not recognition_started:
                            await _start_recognizer(force=True)
                    else:
                        print(f"[Others/VAD] SILENCE (conf={conf:.3f})")
                        await _pause_for_endpoint()

                if frame_target is recognizer and can_feed(frame_generation) and vad.is_speaking and backend != "local":
                    frame_i16 = (
                        np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                    )
                    await _send_asr(frame_i16)

        if vad is not None:
            try:
                leftover = vad.flush()
                if leftover is not None:
                    state.others_last_speech_audio = leftover.astype(np.float32, copy=False)
            except Exception:
                pass

    except asyncio.CancelledError:
        raise
    finally:
        state.others_warm = False
        state.set_others_asr_enabled = None
        state.prepare_others_asr = None
        state.others_asr_selection = None
        state.others_recognition_instance = None
        state.others_audio_generation += 1
        if session_callback is not None:
            session_callback.deactivate()
        await callback.close()
        capture_error = None
        if capture is not None:
            try:
                await asyncio.to_thread(capture.stop)
            except Exception as exc:
                capture_error = exc
                state.others_capture_status = f"error: {exc}"
                logger.exception("[Others/Capture] 退出时清理失败")
            else:
                state.others_capture = None
        if recognizer is not None:
            await retire_recognizer(state, recognizer, executor=state.others_asr_executor)
        if retire_task is not None:
            await asyncio.gather(retire_task, return_exceptions=True)
        speaker_registry.clear()
        if state.others_capture is None:
            state.others_capture_status = "stopped"
            state.others_capture_pid = None
        if capture_error is not None:
            raise capture_error
        print("[Others] 翻译他人管线已停止")
