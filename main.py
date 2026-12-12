"""
甘岚翻译 主入口 - 仅负责服务编排和生命周期管理

所有业务逻辑已拆分至：
- app_state.py          : 集中管理运行时状态
- text_processor.py     : 假名/拼音标注、双语裁剪、显示格式化
- translation_pipeline.py : 翻译器初始化、API 注册表、翻译执行
- audio_capture.py      : PyAudio 初始化、音频流管理、音频捕获
- recognition_handler.py : 语音识别回调（VRChatRecognitionCallback）
"""
import os
import time
import logging
import signal
import asyncio
from contextlib import nullcontext
from typing import Callable, Optional

# Allow PyTorch and DirectML/ONNX stacks to coexist in one process.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# 旧版纯命令行入口继续完全依靠 .env。WebUI 会以 ``import main`` 的方式
# 启动服务，此时绝不加载 .env，也不应用任何用户配置环境变量。
if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()

# 必须先完成 CLI 的 .env 引导，再导入任何会读取 config 的业务模块。
import config

if __name__ == '__main__':
    config.apply_cli_env()

from hot_words_manager import HotWordsManager
from proxy_detector import refresh_system_proxy_env, print_proxy_info
from speech_recognizers.recognizer_factory import (
    asr_credential_id,
    asr_credentials_missing,
    init_dashscope_api_key,
    create_recognizer,
    validate_asr_model,
)
from speech_recognizers.session_switch import SessionCallback, retire_recognizer, suspend_recognizer_for_standby

from osc_manager import osc_manager
from ipc_client import IPCClient
from vrchat_detector import get_mic_status as _get_vrchat_mic_status

# ---- 新模块 ----
from app_state import AppState, get_state, set_state
from streaming_translation import (
    clear_translation_contexts,
    config_from_module,
    reinitialize_translator,
    update_secondary_translator,
)
from streaming_translation.pipeline import (
    _cloud_chat_configured,
    _is_primary_config_changed as _is_primary_translator_config_changed,
    close_translation_apis,
)
from audio_capture import maintain_audio_source, close_audio_stream, audio_capture_task
from recognition_handler import (
    VRChatRecognitionCallback,
    PAUSE_RESUME_BACKENDS,
    is_effective_mic_control_enabled,
)
from others_pipeline import others_translation_task

# 配置日志
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

# ---- 语言检测器工厂 ----
def _create_language_detector():
    """根据当前配置创建语言检测器实例。"""
    if config.LANGUAGE_DETECTOR_TYPE == 'fasttext':
        from language_detectors.fasttext_detector import FasttextDetector
        return FasttextDetector()
    elif config.LANGUAGE_DETECTOR_TYPE == 'enzh':
        from language_detectors.enzh_detector import EnZhDetector
        return EnZhDetector()
    else:  # 默认使用 cjke
        from language_detectors.cjke_detector import CJKEDetector
        return CJKEDetector()


# ============ 向后兼容：供 ui/app.py 等外部模块访问 ============
# ui/app.py 通过 `import main; main.subtitles_state` 访问字幕状态
# 以及 `main.reinitialize_translator` 触发翻译器热重载
# 以下属性保持向后兼容

def _compat_subtitles_state():
    state = get_state()
    if state:
        return state.subtitles_state
    return subtitles_state

# 使用模块级变量做兼容桥接
subtitles_state = {"original": "", "translated": "", "reverse_translated": "", "ongoing": False}
others_subtitles_state = {"lines": [], "display": "", "ongoing": False}
stop_event = None  # 由 main() 设置


def _sync_subtitles_to_module():
    """将 AppState 中的字幕状态同步到模块级变量（供 ui/app.py 轮询读取）。"""
    state = get_state()
    if state:
        if 'self_correction' not in state.subtitles_state:
            subtitles_state.pop('self_correction', None)
        subtitles_state.update(state.subtitles_state)
        others_subtitles_state.clear()
        others_subtitles_state.update(state.others_subtitles_state)


def update_subtitles(original: str, translated: str, ongoing: bool, reverse_translated: str = ""):
    """兼容旧接口的 update_subtitles。"""
    state = get_state()
    if state:
        state.update_subtitles(original, translated, ongoing, reverse_translated)
        _sync_subtitles_to_module()
    else:
        subtitles_state["original"] = original
        subtitles_state["translated"] = translated
        subtitles_state["reverse_translated"] = reverse_translated
        subtitles_state["ongoing"] = ongoing


def reinitialize_translator_compat():
    state = get_state()
    if state:
        if state.recognition_callback is not None:
            state.recognition_callback.invalidate_correction_if_config_changed()
        # 翻译关闭时跳过（重）构建翻译器，避免未配置对应 API Key 时报错。
        # 运行时重新开启翻译会再次调用本函数并正常构建。
        needs_translator = (
            getattr(config, 'ENABLE_TRANSLATION', True)
            or 'others' in state.mode_tasks
        )
        if state.translator is None and not needs_translator:
            return
        cfg = config_from_module(config)
        if _translation_credentials_missing():
            return
        if state.translator is None or _is_primary_translator_config_changed(state, cfg):
            was_local = getattr(state, "translation_api_type", None) == "local_llm"
            try:
                reinitialize_translator(state, cfg)
            except ValueError:
                if not was_local or cfg.translation_api_type == "local_llm":
                    raise
                # Keep recognition alive while the user configures the cloud backend.
                state.translation_api_type = cfg.translation_api_type
                _refresh_ipc_translator_reference(state)
                return
        else:
            update_secondary_translator(state, cfg)
        _refresh_ipc_translator_reference(state)
        loop = state.main_loop
        if loop is not None and loop.is_running():
            state.schedule_runtime_task(osc_manager.apply_runtime_config, app_name="甘岚翻译")


def clear_translator_contexts_compat():
    state = get_state()
    if state:
        cleared = clear_translation_contexts(state)
        if cleared:
            logger.info('[Translator] Cleared %s context buffer(s)', cleared)


def _refresh_ipc_translator_reference(state):
    ipc_client = getattr(osc_manager, '_ipc_client', None)
    if ipc_client is None:
        return
    setter = getattr(ipc_client, 'set_translator', None)
    if callable(setter):
        setter(state.translator)


# ============ 识别控制 ============

def _dictation_active(state):
    callback = getattr(state, 'recognition_callback', None)
    return getattr(callback, 'dictation_status', 'idle') in ('listening', 'thinking')


async def self_dictation_action(state, callback, action):
    async def drain():
        async with state.self_asr_control:
            if state.recognition_callback is not callback or callback.dictation_status != 'thinking':
                return
            await _stop_self_recognition(state)
            flush = getattr(state.recognition_instance, 'flush_pending', None)
            if flush is not None:
                await asyncio.get_running_loop().run_in_executor(state.executor, flush)

    async def restore():
        async with state.self_asr_control:
            if (
                state.recognition_callback is callback and not callback._closed
                and state.self_enabled and not _dictation_active(state) and not state.recognition_active
                and (not config.SYNC_VRC_MIC_STATE or state.vrchat_mic_open)
            ):
                try:
                    await _start_self_recognition(state)
                except Exception:
                    logger.warning('Could not resume recognition after dictation')

    async with state.self_asr_control:
        if not state.self_enabled or state.recognition_callback is not callback or callback._closed:
            return None
        if action == 'stop' or (action == 'toggle' and callback.dictation_status == 'listening'):
            return callback.stop_dictation(drain=drain, restore=restore)
        fields = callback.start_dictation()
        if fields['dictation_status'] == 'listening':
            if state.mute_delay_task and not state.mute_delay_task.done():
                state.mute_delay_task.cancel()
            if not state.recognition_active:
                callback._dictation_forced_resume = True
                try:
                    await _start_self_recognition(state)
                except Exception:
                    callback.stop_dictation()
                    return None
        return fields


async def stop_recognition_async(state):
    """异步暂停或停止识别服务"""
    async with state.self_asr_control:
        await _stop_self_recognition(state)


async def _stop_self_recognition(state, *, warm_off=False):
    if not state.recognition_active and not (warm_off and state.recognition_started):
        return
    state.recognition_active = False
    if not warm_off:
        _reset_self_audio(state)
    recognizer = state.recognition_instance
    backend = state.current_asr_backend
    loop = asyncio.get_running_loop()
    try:
        if warm_off:
            await loop.run_in_executor(state.asr_send_executor, suspend_recognizer_for_standby, recognizer, backend)
        else:
            await loop.run_in_executor(state.asr_send_executor, recognizer.pause)
    except Exception:
        logger.warning('[ASR] 无法暂停自我识别')
    finally:
        if (warm_off and backend != 'local') or backend not in PAUSE_RESUME_BACKENDS:
            state.recognition_started = False


def _reset_self_audio(state):
    if state.vad_processor is not None:
        try:
            state.vad_processor.reset()
        except Exception:
            pass
    state._vad_was_speaking = False
    state._vad_pending_samples = None
    state.bump_audio_send_generation()


def _cancel_mute_delay(state):
    task, state.mute_delay_task = state.mute_delay_task, None
    if task and not task.done():
        task.cancel()


async def start_recognition_async(state):
    """异步开始或恢复识别服务"""
    async with state.self_asr_control:
        await _start_self_recognition(state)


async def _start_self_recognition(state):
    if (
        not state.self_enabled or state.recognition_instance is None or state.recognition_active
        or state.mode_status['self'].startswith('standby')
        or asr_credentials_missing(state.current_asr_backend)
    ):
        return

    loop = asyncio.get_running_loop()
    generation = state.audio_send_generation

    try:
        if state.current_asr_backend in PAUSE_RESUME_BACKENDS and state.recognition_started:
            await loop.run_in_executor(state.asr_send_executor, state.recognition_instance.resume)
        else:
            await loop.run_in_executor(state.asr_send_executor, state.recognition_instance.start)
            state.recognition_started = True
    except Exception:
        state.recognition_active = False
        raise

    if not state.self_enabled or generation != state.audio_send_generation:
        return
    state.bump_audio_send_generation()
    state.recognition_active = True

    # 识别重新开始/恢复，解除"撤回作废"的结果丢弃状态
    if state.recognition_callback is not None:
        state.recognition_callback.reopen_outputs()
    if state.self_asr_callback is not None:
        state.self_asr_callback.activate()


async def handle_mute_change(state, is_muted):
    """处理静音状态变化的回调函数"""
    if not config.SYNC_VRC_MIC_STATE or not state.self_enabled:
        return
    # 快速开关麦克风以清空消息框：短时间内连续两次收到静音消息则清空聊天框。
    if is_muted and not _dictation_active(state) and getattr(config, 'ENABLE_DOUBLE_MUTE_CLEAR', True):
        now = time.monotonic()
        window = getattr(config, 'DOUBLE_MUTE_CLEAR_WINDOW_SECONDS', 0.8)
        last = state.last_mute_engaged_time
        if last is not None and (now - last) <= window:
            print('[OSC] 检测到快速开关麦克风，清空聊天框并撤回之前的内容')
            # 撤回作废：丢弃之前已发出的识别/翻译请求迟到返回的结果
            if state.recognition_callback is not None:
                state.recognition_callback.discard_pending_outputs()
            await osc_manager.clear_chatbox()
            state.last_mute_engaged_time = None  # 重置，避免连续误触发
        else:
            state.last_mute_engaged_time = now

    await _apply_mic_gate(state, is_muted)


async def _apply_mic_gate(state, is_muted):
    """按 VRChat 麦克风状态启停自我识别（不含「快速开关清空聊天框」逻辑）。"""
    if not state.self_enabled or _dictation_active(state) or not is_effective_mic_control_enabled(state.current_asr_backend):
        return

    if state.recognition_instance is None:
        print('[ASR] 识别实例未初始化')
        return

    stop_word = '暂停' if state.current_asr_backend in PAUSE_RESUME_BACKENDS else '停止'
    start_word = (
        '恢复'
        if state.current_asr_backend in PAUSE_RESUME_BACKENDS and state.recognition_started
        else '开始'
    )

    if is_muted:
        if state.recognition_active:
            if state.mute_delay_task and not state.mute_delay_task.done():
                state.mute_delay_task.cancel()

            if config.MUTE_DELAY_SECONDS > 0:
                print(f'[ASR] 检测到静音，将在 {config.MUTE_DELAY_SECONDS} 秒后{stop_word}语音识别...')

                async def delayed_stop():
                    try:
                        await asyncio.sleep(config.MUTE_DELAY_SECONDS)
                        async with state.self_asr_control:
                            if config.SYNC_VRC_MIC_STATE and state.self_enabled and not _dictation_active(state):
                                await _stop_self_recognition(state)
                    except asyncio.CancelledError:
                        print('[ASR] 停止识别已取消（取消静音）')
                        raise

                state.mute_delay_task = state.track_runtime_task(asyncio.create_task(delayed_stop()))
            else:
                print(f'[ASR] 检测到静音，立即{stop_word}语音识别...')
                await stop_recognition_async(state)
                logger.info('[ASR] 语音识别已%s', stop_word)
    else:
        if state.mute_delay_task and not state.mute_delay_task.done():
            state.mute_delay_task.cancel()
            print('[ASR] 检测到取消静音，已取消延迟停止任务')

        if not state.recognition_active:
            print(f'[ASR] 检测到取消静音，{start_word}语音识别...')
            await start_recognition_async(state)
            logger.info('[ASR] 语音识别已%s', start_word)


# 收到 OSC 静音推送后这么久之内，轮询不按 OSCQuery 结果改识别状态
OSC_MUTE_EVENT_GRACE_SECONDS = 2.0


async def _refresh_vrchat_mic_state(state, gate: bool, *, force=False) -> None:
    """检测 VRChat 麦克风，更新网页显示；gate=True 时顺便按状态启停自我识别。

    麦克风关着 / VRChat 没开 → 停识别；开着 → 开识别。
    VRChat 开着但读不到 MuteSelf（没开 OSC）时 should_translate 为 True，照旧识别。
    """
    if not config.SYNC_VRC_MIC_STATE or not state.self_enabled:
        return
    revision = state.mic_sync_revision
    last_push = state.last_osc_mute_event_at
    try:
        # 每次重读配置，便于 UI 改设置后无需重启服务
        detection_enabled = bool(getattr(config, 'VRCHAT_MIC_DETECTION_ENABLED', True))
        user_override = getattr(config, 'VRCHAT_MIC_USER_OPEN', None)
        has_override = user_override is not None

        if detection_enabled:
            mute_value = osc_manager.last_mute_value
            # tasklist + OSCQuery HTTP 都是阻塞调用，放到线程里
            status = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: _get_vrchat_mic_status(
                    user_assumed_open=user_override,
                    has_user_override=has_override,
                    pushed_mute_self=mute_value,
                ),
            )
            mic_open = status.should_translate
            detail = status.detail
            if hasattr(status, "to_dict"):
                state.vrchat_mic_snapshot = (user_override, mute_value, time.time(), status.to_dict())
        else:
            # 用户关闭了自动检测，按用户偏好
            mic_open = bool(user_override) if user_override is not None else True
            detail = "已关闭自动检测"
    except Exception:
        mic_open, detail = True, "检测异常"

    if not config.SYNC_VRC_MIC_STATE or not state.self_enabled or revision != state.mic_sync_revision:
        return
    if last_push != state.last_osc_mute_event_at:
        return
    if not force and last_push is not None and time.monotonic() - last_push < OSC_MUTE_EVENT_GRACE_SECONDS:
        return
    state.vrchat_mic_open = mic_open
    state.vrchat_mic_detail = detail
    state.vrchat_mic_checked_at = time.time()
    if not gate:
        return
    # 静音延迟停止还在倒计时，交给它处理
    if state.mute_delay_task and not state.mute_delay_task.done():
        return
    if mic_open and not state.recognition_active:
        print(f'[VRChat 麦克风] 已开启（{state.vrchat_mic_detail}），启动自我识别')
        await _apply_mic_gate(state, False)
    elif not mic_open and state.recognition_active:
        print(f'[VRChat 麦克风] 未开启（{state.vrchat_mic_detail}），停止自我识别以节省消耗')
        await _apply_mic_gate(state, True)


async def apply_vrc_mic_sync(state):
    state.mic_sync_revision += 1
    state.last_mute_engaged_time = None
    _cancel_mute_delay(state)
    if not config.SYNC_VRC_MIC_STATE:
        state.vrchat_mic_open = True
        state.vrchat_mic_detail = ""
    if not state.self_enabled or state.recognition_instance is None:
        return
    if config.SYNC_VRC_MIC_STATE:
        await _refresh_vrchat_mic_state(state, gate=True, force=True)
    elif not _dictation_active(state):
        await start_recognition_async(state)


def _make_mute_callback(state):
    """创建同步桥接回调：将 OSC 线程中的静音事件安全投递到主事件循环。"""
    def handle_mute_change_sync(is_muted):
        if not config.SYNC_VRC_MIC_STATE or not state.self_enabled:
            return
        # OSC 推过来的 MuteSelf 比 3 秒轮询快，先同步给网页显示
        if (
            getattr(config, 'VRCHAT_MIC_DETECTION_ENABLED', True)
            and getattr(config, 'VRCHAT_MIC_USER_OPEN', None) is None
        ):
            state.vrchat_mic_open = not bool(is_muted)
            state.vrchat_mic_detail = f"OSC: MuteSelf={bool(is_muted)}（麦克风{'已静音' if is_muted else '开着'}）"
            state.vrchat_mic_checked_at = time.time()
        # 推送刚到时，轮询那边先别按 OSCQuery 结果改识别状态，免得来回跳
        state.last_osc_mute_event_at = time.monotonic()
        loop = state.main_loop
        if loop is None or not loop.is_running():
            logger.warning('[ASR] 主事件循环不可用，忽略静音状态变化')
            return
        try:
            loop.call_soon_threadsafe(state.schedule_runtime_task, handle_mute_change, state, is_muted)
        except Exception as e:
            logger.error('[ASR] 投递静音状态变化失败: %s', e)
    return handle_mute_change_sync


def signal_handler(sig, frame):
    print('Ctrl+C pressed, stop recognition ...')
    state = get_state()
    if state and state.stop_event is not None:
        try:
            loop = asyncio.get_event_loop()
            loop.call_soon_threadsafe(state.stop_event.set)
        except Exception:
            state.stop_event.set()


# ============ 主入口 ============

# ============ 两个模式：自我 / 他人 ============
# 服务（main）只负责公共部分：翻译器、OSC、IPC、字幕同步。
# 三个模式是服务里各自独立的任务，可以单独启停，也可以同时运行。
# 最后一个模式停掉后服务自动退出。

MODES = ('self', 'others')


def _ensure_translator(state) -> None:
    """按需构建翻译器（他人、空间截图及启用了翻译的自我共用）。失败时抛异常。"""
    if state.translator is not None:
        return
    reinitialize_translator(state, config_from_module(config))
    _refresh_ipc_translator_reference(state)


def _load_self_hot_words(backend, local_engine):
    """Load the hot words needed by the new self recognizer."""
    vocabulary_id = None
    corpus_text: Optional[str] = None
    hot_word_entries: Optional[list] = None
    if not (config.ENABLE_HOT_WORDS and backend in {'qwen', 'qwen_audio3', 'dashscope', 'local'}):
        return vocabulary_id, corpus_text, hot_word_entries
    print('\n[热词] 初始化热词资源...')
    try:
        hot_words_manager = HotWordsManager(
            api_key=str(getattr(config, 'DASHSCOPE_API_KEY', '') or '').strip()
        )
        hot_words_manager.load_all_hot_words()
        entries = [entry for entry in hot_words_manager.get_hot_words() if entry.get('text')]
        words = [entry.get('text') for entry in entries]
        if backend == 'qwen':
            if words:
                corpus_text = "\n".join(words)
                print(f'[热词] 已生成 Qwen 语料文本，共 {len(words)} 条\n')
            else:
                print('[热词] 未加载到热词条目，跳过 Qwen 语料配置\n')
        elif backend == 'qwen_audio3':
            # Qwen-Audio-3.0 支持即时热词，直接下发词条与权重，无需创建热词表
            if entries:
                hot_word_entries = entries
                print(f'[热词] 已准备 Qwen-Audio-3.0 即时热词，共 {len(entries)} 条\n')
            else:
                print('[热词] 未加载到热词条目，跳过即时热词配置\n')
        elif backend == 'local':
            if words and local_engine == 'qwen3-asr':
                corpus_text = "\n".join(words)
                print(f'[热词] 已生成本地 Qwen3-ASR 语料文本，共 {len(words)} 条\n')
            elif words:
                print(
                    f'[热词] 已加载 {len(words)} 条热词；当前本地引擎为 {local_engine}，'
                    '仅 qwen3-asr 会使用语料注入\n'
                )
            else:
                print('[热词] 未加载到热词条目，跳过本地语料配置\n')
        else:
            vocabulary_id = hot_words_manager.create_vocabulary(
                target_model='fun-asr-realtime',
            )
            print(f'[热词] 热词表创建成功，ID: {vocabulary_id}\n')
    except Exception as e:
        print(f'[热词] 热词初始化失败: {e}')
        print('[热词] 将继续运行但不使用热词\n')
        return None, None, None
    return vocabulary_id, corpus_text, hot_word_entries


def _create_self_vad(backend):
    """统一 VAD：在线 API 发送门控（本地 ASR 走识别器内部 VAD，此处不处理）。"""
    if backend == 'local':
        print('[VAD] — 本地 ASR 后端：门控由识别器内部 VAD 负责，采集侧不做门控')
        return
    if not config.VAD_ENABLED:
        print('[VAD] — VAD 未启用（VAD_ENABLED=False）')
        return
    try:
        from local_asr.model_manager import is_silero_cached, download_silero
        from local_asr.vad_processor import VADProcessor

        if not is_silero_cached():
            print('[VAD] Silero ONNX 模型未下载，正在自动下载...')
            download_silero()

        print('[VAD] Silero ONNX 模型就绪，正在初始化...')
        processor = VADProcessor(
            sample_rate=config.SAMPLE_RATE,
            threshold=config.LOCAL_VAD_THRESHOLD,
            min_speech_duration=config.LOCAL_VAD_MIN_SPEECH_DURATION,
            chunk_duration=512.0 / config.SAMPLE_RATE,
            pre_speech_duration=config.LOCAL_VAD_PRE_SPEECH_DURATION,
        )
        processor.update_settings({
            'vad_mode': 'silero',
            'vad_threshold': config.LOCAL_VAD_THRESHOLD,
            'min_speech_duration': config.LOCAL_VAD_MIN_SPEECH_DURATION,
            'silence_duration': config.LOCAL_VAD_SILENCE_DURATION,
            'pre_speech_duration': config.LOCAL_VAD_PRE_SPEECH_DURATION,
        })
        print('[VAD] ✓ 在线 API VAD 发送门控已启用')
        print(f'[VAD]   threshold={processor.threshold:.2f} '
              f'min_speech={config.LOCAL_VAD_MIN_SPEECH_DURATION:.1f}s '
              f'silence={config.LOCAL_VAD_SILENCE_DURATION:.1f}s '
              f'mode={processor.mode}')
        return processor
    except Exception as e:
        import traceback
        print(f'[VAD] ✗ 初始化失败，VAD 门控未启用: {e}')
        traceback.print_exc()
        return None


def _build_self_asr(state, selection, loop, *, active):
    backend, local_engine = selection
    validate_asr_model(backend, local_engine)
    processor = _create_self_vad(backend)
    vocabulary_id, corpus_text, hot_word_entries = _load_self_hot_words(backend, local_engine)
    callback = VRChatRecognitionCallback(state)
    callback.loop = loop
    session_callback = SessionCallback(callback, backend, active=active)
    recognizer = create_recognizer(
        backend=backend,
        local_engine=local_engine,
        callback=session_callback,
        sample_rate=config.SAMPLE_RATE,
        audio_format=config.FORMAT_PCM,
        source_language=config.SOURCE_LANGUAGE,
        vocabulary_id=vocabulary_id,
        corpus_text=corpus_text,
        hot_words=hot_word_entries,
        enable_vad=config.ENABLE_VAD,
        vad_threshold=config.VAD_THRESHOLD,
        vad_silence_duration_ms=config.VAD_SILENCE_DURATION_MS,
        keepalive_interval=config.KEEPALIVE_INTERVAL,
    )
    return recognizer, callback, session_callback, processor, vocabulary_id


def _install_self_asr(state, selection, prepared):
    recognizer, callback, session_callback, processor, vocabulary_id = prepared
    state.current_asr_backend = selection[0]
    state.self_asr_selection = selection
    state.self_asr_credential_id = asr_credential_id(selection[0])
    state.recognition_instance = recognizer
    state.recognition_callback = callback
    state.self_asr_callback = session_callback
    state.vocabulary_id = vocabulary_id
    state.vad_processor = processor
    state.vad_enabled = processor is not None
    state._vad_pending_samples = None
    state._vad_was_speaking = False
    state.bump_audio_send_generation()


async def _setup_self_mode(state) -> None:
    """自我模式的准备工作：识别器、VAD、热词、麦克风。失败时抛异常。"""
    selection = config.resolve_asr_model(config.selected_asr_models()[0])
    backend = selection[0]
    print(f'[ASR] 目标识别后端: {backend}')
    state.recognition_active = False
    state.recognition_started = False

    if config.ENABLE_TRANSLATION:
        _ensure_translator(state)

    loop = asyncio.get_running_loop()
    prepared = await asyncio.to_thread(_build_self_asr, state, selection, loop, active=False)
    _install_self_asr(state, selection, prepared)
    osc_manager.set_mute_callback(_make_mute_callback(state))
    print('[OSC] 已设置静音状态回调')
    if state.vocabulary_id and backend == 'dashscope':
        print(f'[ASR] 使用热词表: {state.vocabulary_id}')
    if backend == 'qwen':
        vad_status = '启用' if config.ENABLE_VAD else '禁用'
        print(f'[ASR] VAD状态: {vad_status}')
        if config.ENABLE_VAD:
            print(f'[ASR] VAD配置: 阈值={config.VAD_THRESHOLD}, 静音时长={config.VAD_SILENCE_DURATION_MS}ms')
        if config.KEEPALIVE_INTERVAL > 0:
            print(f'[ASR] WebSocket心跳已启用: 间隔={config.KEEPALIVE_INTERVAL}秒')
        else:
            print('[ASR] WebSocket心跳已禁用')
    print('[ASR] 识别实例已创建')

    state.ensure_audio_executor()
    state.ensure_asr_send_executor()
    # The capture loop retries unavailable inputs while the self mode stays running.
    state._audio_selection = None
    await maintain_audio_source(state)

    await apply_vrc_mic_sync(state)


async def _self_mode_run(state) -> None:
    """自我模式主体：音频采集 + 麦克风轮询。被取消时收尾。"""
    capture_task = asyncio.create_task(audio_capture_task(state))

    async def _vrchat_mic_poll_loop():
        """每 3 秒检查一次 VRChat 麦克风状态，并按状态启停自我识别。"""
        while True:
            await asyncio.sleep(3.0)
            await _refresh_vrchat_mic_state(state, gate=True)

    poll_task = asyncio.create_task(_vrchat_mic_poll_loop())
    try:
        await asyncio.gather(capture_task, poll_task)
    finally:
        if state.recognition_callback is not None:
            state.recognition_callback.close_outputs()
        for task in (capture_task, poll_task):
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(capture_task, poll_task, return_exceptions=True)
        await _teardown_self_mode(state)


async def _teardown_self_mode(state) -> None:
    state.self_warm = False
    if state.recognition_callback is not None:
        state.recognition_callback.close_outputs()
    osc_manager.clear_mute_callback()
    mute_task = state.mute_delay_task
    _cancel_mute_delay(state)
    if mute_task is not None:
        await asyncio.gather(mute_task, return_exceptions=True)
    loop = asyncio.get_running_loop()
    if state.recognition_active:
        try:
            await stop_recognition_async(state)
        except Exception:
            pass
    if state.recognition_instance is not None:
        try:
            request_id = await loop.run_in_executor(
                state.executor, state.recognition_instance.get_last_request_id,
            )
            first_delay = await loop.run_in_executor(
                state.executor, state.recognition_instance.get_first_package_delay,
            )
            last_delay = await loop.run_in_executor(
                state.executor, state.recognition_instance.get_last_package_delay,
            )
            print(
                '[Metric] requestId: {}, first package delay ms: {}, last package delay ms: {}'
                .format(request_id, first_delay, last_delay)
            )
        except Exception:
            pass
        try:
            await loop.run_in_executor(state.asr_send_executor, state.recognition_instance.stop)
        except Exception:
            pass
    state.recognition_instance = None
    state.recognition_callback = None
    state.self_asr_selection = None
    state.self_asr_callback = None
    state.recognition_started = False
    state.recognition_active = False
    try:
        await close_audio_stream(state)
    except Exception as exc:
        print(f'[自我] 关闭音频流失败: {exc}')
    state.update_subtitles("", "", False)
    print('[自我] 已停止')


def _mode_label(mode: str) -> str:
    return {'self': '自我', 'others': '他人'}.get(mode, mode)


def _on_mode_task_done(state, mode: str, task: asyncio.Task) -> None:
    error = None if task.cancelled() else task.exception()
    if state.mode_tasks.get(mode) is not task:
        return
    state.mode_tasks.pop(mode)
    if error is not None:
        state.mode_status[mode] = 'error: 运行失败，请检查音频和 API 设置'
        logger.warning('[%s] 运行失败 (%s)', _mode_label(mode), type(error).__name__)
    else:
        state.mode_status[mode] = 'stopped'
    # 最后一个模式停了，服务也退出
    if not state.mode_tasks and not state.keep_alive_when_all_stopped and not any(
        status.startswith('standby') for status in state.mode_status.values()
    ) and state.stop_event is not None and not state.stop_event.is_set():
        print('[服务] 所有模式都已停止，服务退出')
        state.stop_event.set()


async def start_modes(state, modes) -> dict:
    """启动若干模式，返回 {mode: (ok, message)}。已在运行的直接算成功。"""
    async with state.asr_switch_lock:
        for mode in modes:
            if mode in MODES:
                setattr(state, f'{mode}_enabled', True)
        return await _start_modes(state, modes)


def _mode_needs_credentials(mode):
    selected = config.selected_asr_models()
    model = selected[0] if mode == 'self' else selected[1] or selected[0]
    if asr_credentials_missing(config.resolve_asr_model(model)[0]):
        return True
    if mode == 'self' and not config.ENABLE_TRANSLATION:
        return False
    return _translation_credentials_missing()


def _translation_credentials_missing():
    api = config.TRANSLATION_API_TYPE
    if api in {'openrouter', 'openrouter_streaming'}:
        return not _cloud_chat_configured(config_from_module(config))
    return api == 'qwen_mt' and not str(config.DASHSCOPE_API_KEY or '').strip()


def _mode_asr_binding_changed(state, mode):
    selection = getattr(state, f'{mode}_asr_selection')
    if selection is None:
        return False
    models = config.selected_asr_models()
    model = models[0] if mode == 'self' else models[1] or models[0]
    return (
        selection != config.resolve_asr_model(model)
        or getattr(state, f'{mode}_asr_credential_id') != asr_credential_id(selection[0])
    )


async def _refresh_warm_recognizer(state, mode):
    models = config.selected_asr_models()
    if mode == 'others':
        if state.prepare_others_asr is not None:
            _, _, install = await state.prepare_others_asr(config.resolve_asr_model(models[1] or models[0]), verify=False)
            await retire_recognizer(state, install(False), executor=state.others_asr_executor)
        return
    selection = config.resolve_asr_model(models[0])
    async with state.self_asr_control:
        old = state.recognition_instance
        prepared = await asyncio.to_thread(
            _build_self_asr, state, selection, asyncio.get_running_loop(), active=False,
        )
        state.self_asr_callback.deactivate()
        state.recognition_callback.close_outputs()
        _install_self_asr(state, selection, prepared)
        state.recognition_started = state.recognition_active = False
        await retire_recognizer(state, old)


async def _start_modes(state, modes) -> dict:
    results = {}
    for mode in modes:
        if mode not in MODES:
            results[mode] = (False, '未知模式')
            continue
        if not getattr(state, f'{mode}_enabled') or state.stop_event.is_set():
            continue
        existing = state.mode_tasks.get(mode)
        if existing is not None and not existing.done() and existing.cancelling():
            setattr(state, f'{mode}_enabled', False)
            state.mode_status[mode] = 'stopping'
            results[mode] = (False, '正在停止，请稍后再试')
            continue
        if _mode_needs_credentials(mode):
            if state.mode_tasks.get(mode) is not None:
                _set_lane_gate(state, mode, False)
                setattr(state, f'{mode}_enabled', True)
                if mode == 'self':
                    async with state.self_asr_control:
                        await _stop_self_recognition(state, warm_off=True)
            state.mode_status[mode] = 'standby: 待配置 API'
            results[mode] = (True, '待配置 API')
            continue
        binding_changed = _mode_asr_binding_changed(state, mode)
        if not binding_changed and existing is not None and not existing.done() and state.mode_status[mode] == 'running' and (
            mode != 'self' or state.recognition_active
        ):
            results[mode] = (True, '已在运行')
            continue
        warm = existing is not None and not existing.done()
        if not warm:
            state.mode_status[mode] = 'starting'
        try:
            if warm:
                if binding_changed:
                    await _refresh_warm_recognizer(state, mode)
                if mode == 'self':
                    if state.self_enabled:
                        state.mode_status[mode] = 'running'
                    await apply_vrc_mic_sync(state)
                elif state.others_enabled and state.set_others_asr_enabled is not None:
                    state.set_others_asr_enabled(True)
                task = existing
            elif mode == 'self':
                await _setup_self_mode(state)
                task = asyncio.create_task(_self_mode_run(state))
                state.self_warm = True
            else:
                _ensure_translator(state)
                task = asyncio.create_task(others_translation_task(state))
        except Exception as exc:
            logger.warning('[%s] 启动失败 (%s)', _mode_label(mode), type(exc).__name__)
            if mode == 'self' and not warm:
                await _teardown_self_mode(state)
            message = '启动失败，请检查音频和 API 设置'
            if getattr(state, f'{mode}_enabled'):
                state.mode_status[mode] = f'error: {message}'
            results[mode] = (False, message)
            continue
        state.mode_tasks[mode] = task
        state.mode_status[mode] = 'running' if getattr(state, f'{mode}_enabled') else 'stopped'
        if not warm:
            task.add_done_callback(lambda t, m=mode: _on_mode_task_done(state, m, t))
        print(f'[{_mode_label(mode)}] 已启动')
        results[mode] = (True, '已启动')
    return results


async def stop_modes(state, modes) -> dict:
    async with state.asr_switch_lock:
        for mode in modes:
            if mode in MODES:
                _set_lane_gate(state, mode, False)
        if not any(getattr(state, f'{mode}_enabled') for mode in MODES):
            state.stop_event.set()
        if state.keep_alive_when_all_stopped and not state.stop_event.is_set():
            if 'self' in modes:
                async with state.self_asr_control:
                    await _stop_self_recognition(state, warm_off=True)
            return {mode: (True, '已停止') for mode in modes}
        return await _stop_modes(state, modes)


async def _stop_modes(state, modes, *, timeout=8.0) -> dict:
    results = {}
    stopping = {}
    for mode in modes:
        task = state.mode_tasks.get(mode)
        if task is None or task.done():
            state.mode_status[mode] = 'stopped'
            results[mode] = (True, '未在运行')
            continue
        state.mode_status[mode] = 'stopping'
        if mode == 'self' and state.recognition_callback is not None:
            state.recognition_callback.close_outputs()
        if not task.cancelling():
            task.cancel()
        stopping[mode] = task
    if stopping:
        done, _ = await asyncio.wait(stopping.values(), timeout=timeout)
        for mode, task in stopping.items():
            if task not in done:
                results[mode] = (False, '正在停止，请稍后再试')
            elif not task.cancelled() and task.exception() is not None:
                results[mode] = (False, '停止时清理失败，请检查日志')
            else:
                results[mode] = (True, '已停止')
    return results


def submit_mode_action(action: str, modes, timeout: float = 60.0) -> dict:
    """供 Flask 线程调用：在服务事件循环里启动 / 停止模式并等结果。"""
    coro = start_modes if action == 'start' else stop_modes
    return submit_runtime_action(coro, modes, timeout=timeout)


def submit_runtime_action(action, *args, timeout=60.0, **kwargs):
    state = get_state()
    loop = state.main_loop if state is not None else None
    if state is None or loop is None or not loop.is_running():
        raise RuntimeError('服务未运行')
    async def run():
        if not state.accepting_runtime_work:
            raise RuntimeError('服务正在停止')
        state.track_runtime_task(asyncio.current_task())
        return await action(state, *args, **kwargs)

    return asyncio.run_coroutine_threadsafe(run(), loop).result(timeout=timeout)


def _set_lane_gate(state, mode, enabled):
    setattr(state, f'{mode}_enabled', enabled)
    if enabled:
        return
    task = state.mode_tasks.get(mode)
    state.mode_status[mode] = 'stopping' if task and task.cancelling() and not task.done() else 'stopped'
    if mode == 'self':
        _cancel_mute_delay(state)
        state.mic_sync_revision += 1
        state.last_mute_engaged_time = None
        state.recognition_active = False
        _reset_self_audio(state)
        if state.self_asr_callback is not None:
            state.self_asr_callback.deactivate()
        if state.recognition_callback is not None:
            state.recognition_callback.close_outputs()
        state.subtitles_state.pop('self_correction', None)
        state.update_subtitles("", "", False)
        osc_manager.cancel_pending_typing_text()
        generation = state.audio_send_generation
        state.track_runtime_task(asyncio.create_task(osc_manager.set_typing(
            False, guard=lambda: nullcontext(
                generation == state.audio_send_generation and not state.recognition_active
            ),
        )))
    else:
        if state.set_others_asr_enabled is not None:
            state.set_others_asr_enabled(False)
        state.clear_others_subtitles()
    _sync_subtitles_to_module()


async def set_mode_toggles(state, changes, *, keep_service_warm=True, retry_modes=False):
    """Commit gates on the service loop. Audio and provider I/O finish in the background."""
    if keep_service_warm:
        state.keep_alive_when_all_stopped = True
    if 'screenshot' in changes:
        state.screenshot_enabled = changes['screenshot']
    stop_self = False
    start = []
    for mode in MODES:
        enabled = changes.get(mode, getattr(state, f'{mode}_enabled'))
        if mode not in changes and not retry_modes:
            continue
        if not enabled:
            if getattr(state, f'{mode}_enabled'):
                _set_lane_gate(state, mode, False)
                stop_self |= mode == 'self'
            continue
        was_enabled = getattr(state, f'{mode}_enabled')
        missing = _mode_needs_credentials(mode)
        binding_changed = _mode_asr_binding_changed(state, mode)
        if was_enabled and state.mode_status[mode] in {'running', 'starting'} and not missing and not binding_changed:
            continue
        if was_enabled and (missing or binding_changed):
            _set_lane_gate(state, mode, False)
            stop_self |= mode == 'self'
        _set_lane_gate(state, mode, True)
        if missing:
            state.mode_status[mode] = 'standby: 待配置 API'
            continue
        if getattr(state, f'{mode}_warm'):
            state.mode_status[mode] = 'running'
            if mode == 'others' and not binding_changed and state.set_others_asr_enabled is not None:
                state.set_others_asr_enabled(True)
        else:
            state.mode_status[mode] = 'starting'
        start.append(mode)

    if not (start or stop_self):
        return
    previous = state.mode_toggle_task

    async def apply():
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        async with state.asr_switch_lock:
            if stop_self:
                async with state.self_asr_control:
                    await _stop_self_recognition(state, warm_off=True)
            if start:
                await asyncio.gather(*(_start_modes(state, (mode,)) for mode in start))

    state.mode_toggle_task = asyncio.create_task(apply())


async def switch_asr_models(
    state, self_selection, others_selection, *, self_endpoint_changed=False, configured_models=None,
):
    """Validate every affected running lane, then publish both replacements together."""
    async with state.asr_switch_lock:
        prepared_self = prepared_others = None
        staged, retired = [], []
        try:
            self_running = state.recognition_instance is not None and state.mode_status['self'] == 'running'
            others_prepare = state.prepare_others_asr
            others_running = state.mode_status['others'] == 'running'
            if state.mode_status['others'] == 'running' and others_prepare is None:
                raise RuntimeError('他人语音识别正在初始化，请稍后重试')
            if self_running and (self_selection != state.self_asr_selection or (
                self_endpoint_changed and self_selection[0] in {'qwen', 'dashscope', 'qwen_audio3'}
            )):
                prepared_self = await asyncio.to_thread(
                    _build_self_asr, state, self_selection, asyncio.get_running_loop(), active=False,
                )
                recognizer, _, callback, _, _ = prepared_self
                staged.append(recognizer)
                await asyncio.to_thread(callback.start_and_wait, recognizer)
            if others_prepare and (others_selection != state.others_asr_selection or (
                self_endpoint_changed and others_selection[0] in {'qwen', 'dashscope', 'qwen_audio3'}
            )):
                prepared_others = (
                    await others_prepare(others_selection) if others_running
                    else await others_prepare(others_selection, verify=False)
                )
                staged.append(prepared_others[0])

            async with state.self_asr_control:
                if prepared_self and (state.recognition_instance is None or state.mode_status['self'] != 'running'):
                    raise RuntimeError('自我模式状态已变化，请重试')
                if prepared_others and state.prepare_others_asr is not others_prepare:
                    raise RuntimeError('他人模式状态已变化，请重试')
                if prepared_self:
                    prepared_self[2].check_ready()
                if prepared_others and others_running:
                    prepared_others[1].check_ready()
                active = state.recognition_active
                others_capturing = (
                    others_running and state.others_enabled and state.others_capture_status == 'capturing'
                )
                # A dormant remote recognizer should not leave a billed session open.
                if prepared_self and not active and self_selection[0] != 'local':
                    await retire_recognizer(state, prepared_self[0])
                if prepared_others and others_running and not others_capturing and others_selection[0] != 'local':
                    await retire_recognizer(state, prepared_others[0])
                if prepared_self and (state.recognition_instance is None or state.mode_status['self'] != 'running'):
                    raise RuntimeError('自我模式状态已变化，请重试')
                if prepared_others and state.prepare_others_asr is not others_prepare:
                    raise RuntimeError('他人模式状态已变化，请重试')
                if prepared_self and active:
                    prepared_self[2].check_ready()
                if prepared_others and others_capturing:
                    prepared_others[1].check_ready()
                if prepared_self:
                    retired.append(state.recognition_instance)
                    state.self_asr_callback.deactivate()
                    state.recognition_callback.close_outputs()
                    _install_self_asr(state, self_selection, prepared_self)
                    state.recognition_started = active or self_selection[0] == 'local'
                    state.self_asr_callback.activate()
                if prepared_others:
                    retired.append(prepared_others[2](
                        others_capturing or (others_running and state.others_enabled and others_selection[0] == 'local')
                    ))
                if configured_models is not None:
                    config.PREFERRED_ASR_BACKEND, config.OTHERS_ASR_BACKEND = configured_models
                staged.clear()
        finally:
            await asyncio.gather(*(retire_recognizer(state, recognizer) for recognizer in staged + retired))


def submit_asr_switch(self_model, others_model, *, endpoint_changed=False):
    submit_runtime_action(
        switch_asr_models, config.resolve_asr_model(self_model), config.resolve_asr_model(others_model or self_model),
        self_endpoint_changed=endpoint_changed, configured_models=(self_model, others_model), timeout=None,
    )


async def main(
    keep_oscquery_alive: bool = False,
    lifecycle_callback: Optional[Callable[[str, Optional[bool]], None]] = None,
    initial_modes=None,
    keep_alive_when_all_stopped=False,
):
    """服务主函数：准备公共部分，启动 initial_modes，等到所有模式都停了再收尾。"""
    global stop_event

    def emit_lifecycle(lifecycle: str, recognition_active: Optional[bool] = None):
        if lifecycle_callback is not None:
            lifecycle_callback(lifecycle, recognition_active)

    # 创建并注册 AppState
    previous_state = get_state()
    state = AppState()
    if isinstance(previous_state, AppState) and previous_state.main_loop is None:
        state.others_capture, previous_state.others_capture = previous_state.others_capture, None
    if initial_modes is None:
        initial_modes = tuple(mode for mode in MODES if getattr(state, f'{mode}_enabled'))
    for mode in MODES:
        setattr(state, f'{mode}_enabled', False)
    state.keep_alive_when_all_stopped = keep_alive_when_all_stopped
    set_state(state)

    state.update_subtitles("", "", False)
    state.clear_others_subtitles()
    _sync_subtitles_to_module()

    state.main_loop = asyncio.get_running_loop()
    state.stop_event = asyncio.Event()
    stop_event = state.stop_event  # 向后兼容
    emit_lifecycle('starting', False)

    ipc_client = ipc_start = sync_task = None
    try:
        state.ensure_executor()
        state.ensure_audio_executor()

        # 检测并应用系统代理设置
        system_proxies = refresh_system_proxy_env()
        print_proxy_info(system_proxies)

        # 初始化 DashScope API Key
        init_dashscope_api_key()
        print('Initializing ...')

        state.current_asr_backend = config.resolve_asr_model(config.selected_asr_models()[0])[0]
        state.language_detector = _create_language_detector()

        if getattr(config, 'IPC_ENABLED', True):
            ipc_client = IPCClient(translator=state.translator)
            osc_manager.set_ipc_client(ipc_client)
            ipc_start = asyncio.create_task(ipc_client.start())
        else:
            print('[IPC] IPC is disabled in config, using standalone mode')

        # 启动 OSC 服务器（自我发聊天框、收 MuteSelf 都靠它）
        print('[OSC] 启动OSC服务器...')
        await osc_manager.start_server(app_name="甘岚翻译")

        # 只在主线程中设置信号处理器
        try:
            signal.signal(signal.SIGINT, signal_handler)
        except ValueError:
            pass

        # ---- 字幕状态同步任务 ----
        async def _subtitles_sync_loop():
            """定期将 AppState.subtitles_state 同步到模块级变量。"""
            try:
                while not state.stop_event.is_set():
                    _sync_subtitles_to_module()
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass

        sync_task = asyncio.create_task(_subtitles_sync_loop())

        if keep_alive_when_all_stopped:
            await set_mode_toggles(state, {mode: True for mode in initial_modes if mode in MODES})
        else:
            await start_modes(state, initial_modes)
        if not state.keep_alive_when_all_stopped and not state.mode_tasks and not any(
            status.startswith('standby') for status in state.mode_status.values()
        ):
            print('[启动失败] 没有任何模式启动成功，服务停止。')
            state.stop_event.set()
        else:
            emit_lifecycle('running', state.recognition_active)
        await state.stop_event.wait()
    finally:
        emit_lifecycle('stopping', state.recognition_active)
        state.accepting_runtime_work = False
        state.stop_event.set()
        osc_manager.clear_mute_callback()
        for mode in MODES:
            if getattr(state, f'{mode}_enabled'):
                _set_lane_gate(state, mode, False)
        if sync_task is not None:
            sync_task.cancel()
            await asyncio.gather(sync_task, return_exceptions=True)
        if ipc_start is not None:
            ipc_start.cancel()
            await asyncio.gather(ipc_start, return_exceptions=True)

        try:
            await state.drain_runtime_tasks()
            if state.mode_toggle_task is not None:
                await asyncio.gather(state.mode_toggle_task, return_exceptions=True)
            async with state.asr_switch_lock:
                await _stop_modes(state, list(state.mode_tasks), timeout=None)
            await state.drain_runtime_tasks()
            if state.recognition_instance is not None:
                await _teardown_self_mode(state)
            if state.others_capture is not None:
                await asyncio.to_thread(state.others_capture.stop)
                state.others_capture = None
        finally:
            try:
                if ipc_client is not None:
                    await ipc_client.stop()
            finally:
                osc_manager.clear_ipc_client()
                osc_manager.reset_runtime_state()
                try:
                    if not keep_oscquery_alive:
                        await osc_manager.stop_server()
                        from vrchat_detector import close_detector
                        await asyncio.to_thread(close_detector)
                finally:
                    executors = (state.audio_executor, state.asr_send_executor, state.others_asr_executor, state.executor)
                    await asyncio.gather(*(asyncio.to_thread(executor.shutdown, wait=True) for executor in executors))
                    await asyncio.to_thread(close_translation_apis, state)
                    clear_translator_contexts_compat()
                    state.main_loop = None
                    stop_event = None
                    emit_lifecycle('stopped', False)


# main function
if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\nProgram terminated by user.')
    finally:
        print('Cleanup completed.')
