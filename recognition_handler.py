"""
识别回调处理模块 - 负责语音识别事件的处理和翻译协调
"""
import asyncio
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Optional
from uuid import uuid4

import config
from app_state import AppState
from osc_manager import osc_manager
import self_correction as correction
import self_dictation
from self_confirm import PendingDraft, apply_draft_edit, draft_payload, join_source, matches_version, undo_draft
from speech_recognizers.base_speech_recognizer import (
    RecognitionEvent,
    SpeechRecognitionCallback,
)
from text_processor import (
    normalize_optional_language_code,
    normalize_lang_code,
    language_code_for_osc_tag,
    resolve_output_target_language,
    get_display_text,
    get_display_translation_text,
    build_streaming_output_line,
    build_dual_output_display,
    build_tagged_translation_display,
)
from streaming_translation import (
    config_from_module,
    ensure_secondary_translator,
    reverse_translation,
    translate_with_backend,
)
from streaming_translation.api.openrouter import CORRECTION_JSON_TIMEOUT_SECONDS
from streaming_translation.pipeline import correction_json_request
from vrcx_context_bridge import build_translation_context_prefix

logger = logging.getLogger(__name__)

PAUSE_RESUME_BACKENDS = {'qwen', 'local'}

_CORRECTION_CONFIG_KEYS = (
    'SELF_CORRECTION_MODE', 'SELF_ASR_GLOSSARY_FIX_ENABLED', 'PREFERRED_ASR_BACKEND',
    'ENABLE_TRANSLATION', 'SOURCE_LANGUAGE', 'TARGET_LANGUAGE', 'SECONDARY_TARGET_LANGUAGE',
    'FALLBACK_LANGUAGE', 'TRANSLATION_API_TYPE', 'TRANSLATION_CONTEXT_SIZE',
    'TRANSLATION_CONTEXT_AWARE', 'CONTEXT_PREFIX', 'ENABLE_REVERSE_TRANSLATION',
    'SMART_TARGET_PRIMARY_ENABLED', 'SMART_TARGET_SECONDARY_ENABLED',
    'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 'SMART_TARGET_LANGUAGE_STRATEGY',
    'SMART_TARGET_LANGUAGE_WINDOW_SIZE', 'SMART_TARGET_LANGUAGE_EXCLUDE_SELF_LANGUAGE',
    'SMART_TARGET_LANGUAGE_FALLBACK', 'LLM_BASE_URL', 'LLM_MODEL', 'LLM_API_KEY',
    'OPENAI_API_KEY', 'LLM_TRANSLATION_TEMPERATURE', 'LLM_TRANSLATION_TIMEOUT',
    'LLM_TRANSLATION_MAX_RETRIES',
    'LLM_TRANSLATION_FORMALITY', 'LLM_TRANSLATION_STYLE', 'OPENAI_COMPAT_EXTRA_BODY_JSON',
    'LLM_PARALLEL_FASTEST_MODE', 'DASHSCOPE_API_KEY', 'USE_INTERNATIONAL_ENDPOINT',
    'SHOW_ORIGINAL_AND_LANG_TAG', 'ENABLE_JA_FURIGANA', 'ENABLE_ZH_PINYIN',
    'ENABLE_ARABIC_RESHAPER', 'REMOVE_TRAILING_PERIOD', 'TEXT_FANCY_STYLE',
)


@dataclass(frozen=True)
class FinalPlan:
    source: str
    source_setting: str
    primary_target: Optional[str]
    secondary_target: Optional[str]
    primary_required: bool
    secondary_required: bool
    primary: object
    secondary: object
    backwards: object
    reverse_required: bool
    context_prefix: str


@dataclass(frozen=True)
class FinalSnapshot:
    text: str
    primary: str
    secondary: Optional[str]
    reverse: str
    diff: tuple = ()
    glossary: tuple = ()


@dataclass
class EditableUtterance:
    utterance_id: str
    generation: int
    plan: FinalPlan
    snapshot: FinalSnapshot
    revision: int = 0
    previous: list[FinalSnapshot] = field(default_factory=list)


def _translation_context_prefix() -> str:
    return build_translation_context_prefix(getattr(config, 'CONTEXT_PREFIX', ''))


def _emit_self_result(*, text, source_lang, translated_text, actual_target, primary_should_translate,
                      secondary_text, secondary_target, osc_text) -> None:
    """告诉插件：自我翻译出了一句终句（插件在自己的线程里收到，不耽误发送）。"""
    try:
        import plugin_manager
        plugin_manager.emit('self_result', {
            'source': text or '',
            'source_lang': source_lang or '',
            'translation': (translated_text or '') if primary_should_translate else '',
            'target_lang': (actual_target or '') if primary_should_translate else '',
            'secondary_translation': secondary_text or '',
            'secondary_lang': secondary_target or '',
            'chatbox': osc_text or '',
        })
    except Exception:
        logger.debug('插件事件发送失败', exc_info=True)


def is_effective_mic_control_enabled(backend: str) -> bool:
    return bool(getattr(config, 'SYNC_VRC_MIC_STATE', False))


def should_output_partial_results(backend: str) -> bool:
    return bool(config.SHOW_PARTIAL_RESULTS)


class VRChatRecognitionCallback(SpeechRecognitionCallback):
    """语音识别回调 — 处理部分结果和最终结果的翻译与输出。"""

    def __init__(self, state):
        """
        Args:
            state: AppState 实例，提供翻译器、executor 等运行时依赖。
        """
        self.state = state
        self.loop = None  # 将在主线程中设置
        self.last_partial_translation = None
        self.last_partial_translation_secondary = None
        self.translating_partial = False
        self.last_partial_source_segment = None
        self.pending_partial_segment = None
        self._partial_request_seq = 0
        self._latest_partial_request_id = 0
        self._partial_inflight = 0
        self._finalized_seq = 0
        self._final_output_version = 0
        self._final_translate_request_seq = 0
        self._async_result_seq = 0
        self._latest_applied_async_result_seq = 0
        self._latest_applied_final_seq = 0
        self._session_generation = 0
        self._translate_ordering_lock = threading.RLock()
        self._last_osc_typing_ongoing = False
        self._partial_debounce_handle: Optional[asyncio.TimerHandle] = None
        self._discard_results = False
        self._discard_deadline = 0.0
        self._closed = False
        self._correction_serial = 0
        self._correction_config = None
        self._editable: Optional[EditableUtterance] = None
        self._continuation: Optional[correction.Continuation] = None
        self._continuation_timer = None
        self._correction_busy = False
        self._glossary_draft = ''
        self._confirming = None
        self._next_pending = None
        self._confirm_status = 'idle'
        self._continuation_draft = None
        self.dictation_status = 'idle'
        self._dictation_parts: list[str] = []
        self._dictation_partial = ''
        self._dictation_generation = 0
        self._dictation_saved_pending = ''
        self._dictation_forced_resume = False
        self._dictation_draining = False

    def discard_pending_outputs(self) -> None:
        """撤回作废：丢弃所有在途及随后迟到的识别/翻译结果，不再发送到 OSC。

        - 递增 session_generation：让已派发的异步翻译任务在返回事件循环时被丢弃。
        - 设置丢弃标志与截止时间：让随后迟到的识别结果（on_result）在窗口内被直接忽略。
        - 重置流式翻译状态并清空字幕显示。

        识别重新开始/恢复（resume_outputs / on_session_started）会立即解除丢弃。
        """
        self._cancel_partial_debounce()
        with self._translate_ordering_lock:
            self._session_generation += 1
            self._invalidate_correction_locked()
            self._invalidate_pending_locked()
            self._discard_results = True
            window = max(
                0.0, float(getattr(config, 'DOUBLE_MUTE_CLEAR_DISCARD_WINDOW_SECONDS', 2.0)),
            )
            self._discard_deadline = time.monotonic() + window
            self._reset_partial_translation_state()
            self._last_osc_typing_ongoing = False
            try:
                self.state.update_subtitles("", "", False, "")
            except Exception:
                pass

    def close_outputs(self) -> None:
        """Invalidate work immediately when self mode stops."""
        with self._translate_ordering_lock:
            if self._closed:
                return
            self._closed = True
            self._reset_dictation_locked()
            self._session_generation += 1
            self._invalidate_correction_locked()
            self._invalidate_pending_locked()
        self._cancel_partial_debounce()

    def _config_signature(self) -> tuple:
        return tuple(getattr(config, name, None) for name in _CORRECTION_CONFIG_KEYS)

    def invalidate_correction(self) -> None:
        with self._translate_ordering_lock:
            self._invalidate_correction_locked()
            self._correction_config = None

    def invalidate_correction_if_config_changed(self) -> None:
        with self._translate_ordering_lock:
            if self._correction_config is not None and self._correction_config != self._config_signature():
                self._invalidate_correction_locked()
                self._correction_config = None

    @contextmanager
    def updating_config(self):
        """Serialize a config change with the final validity check and publication."""
        with self._translate_ordering_lock:
            try:
                yield
            finally:
                self.invalidate_correction_if_config_changed()

    def _clear_continuation_locked(self) -> None:
        self._continuation = None
        self._continuation_draft = None
        if self._continuation_timer is not None:
            self._continuation_timer.cancel()
            self._continuation_timer = None

    def _invalidate_correction_locked(self) -> None:
        self._correction_serial += 1
        self._editable = None
        self._clear_continuation_locked()
        self._correction_busy = False
        self._glossary_draft = ''
        self.state.subtitles_state.pop('self_correction', None)
        draft = self.state.pending_self_draft
        if draft and draft.correction.get('status') in ('waiting', 'processing'):
            draft.revision += 1
            draft.report('failed', 'unavailable')

    def _invalidate_pending_locked(self):
        self.state.pending_self_draft = None
        self._confirming = self._next_pending = None
        self._confirm_status = 'idle'

    def set_confirm_mode(self, enabled):
        with self._translate_ordering_lock:
            if enabled == config.SELF_CONFIRM_BEFORE_SEND:
                return
            if self.dictation_status != 'idle':
                config.SELF_CONFIRM_BEFORE_SEND = enabled
                return
            osc_manager.cancel_pending_typing_text()
            config.SELF_CONFIRM_BEFORE_SEND = enabled
            self._session_generation += 1
            self.invalidate_correction_if_config_changed()
            published = self._editable
            self._invalidate_correction_locked()
            if published is not None:
                self._editable = replace(published, generation=self._session_generation)
                if published.revision or published.snapshot.glossary:
                    self._report_correction_locked('applied', 'applied' if published.revision else 'glossary')
            self._invalidate_pending_locked()
            self._reset_partial_translation_state()
            self._cancel_partial_debounce()
            if self.state.subtitles_state.get('ongoing'):
                self.state.subtitles_state.update(self.state.last_self_final)
            if self._last_osc_typing_ongoing:
                self._last_osc_typing_ongoing = False
                self._set_self_typing(False)

    def pending_payload(self):
        with self._translate_ordering_lock:
            return {
                **draft_payload(self.state.pending_self_draft, self._confirming, self._confirm_status),
                'dictation_status': self.dictation_status,
                'dictation_preview': self._dictation_text_locked(),
            }

    def _dictation_text_locked(self):
        result = ''
        for part in self._dictation_parts:
            result = join_source(result, part)
        return join_source(result, self._dictation_partial)

    def _reset_dictation_locked(self):
        self._dictation_generation += 1
        self.dictation_status = 'idle'
        self._dictation_parts.clear()
        self._dictation_partial = self._dictation_saved_pending = ''
        self._dictation_draining = self._dictation_forced_resume = False

    def start_dictation(self):
        with self._translate_ordering_lock:
            if self._closed or self.dictation_status != 'idle' or self._confirming is not None:
                return self.pending_payload()
            self._reset_dictation_locked()
            self.dictation_status = 'listening'
            draft = self.state.pending_self_draft
            self._dictation_saved_pending = draft.text if draft else ''
            self._session_generation += 1
            self._invalidate_correction_locked()
            self.resume_outputs()
            self._cancel_partial_debounce()
            self._reset_partial_translation_state()
            osc_manager.cancel_pending_typing_text()
            if self._last_osc_typing_ongoing:
                self._last_osc_typing_ongoing = False
                self._set_self_typing(False)
            return self.pending_payload()

    def stop_dictation(self, *, drain=None, restore=None):
        with self._translate_ordering_lock:
            if self.dictation_status != 'listening':
                return self.pending_payload()
            self.dictation_status = 'thinking'
            self._dictation_draining = drain is not None
            generation = self._dictation_generation
            if drain is None:
                staged = self._stage_dictation_locked()
                if staged is None:
                    return self.pending_payload()
            else:
                staged = None
            if not self._schedule_correction_work(self._finish_dictation, generation, staged, drain, restore):
                threading.Thread(
                    target=lambda: asyncio.run(self._finish_dictation(generation, staged, drain, restore)),
                    name='self-dictation', daemon=True,
                ).start()
            return self.pending_payload()

    def _stage_dictation_locked(self):
        self._dictation_draining = False
        raw = self._dictation_text_locked()
        if not raw:
            self._reset_dictation_locked()
            return None
        combined = join_source(self._dictation_saved_pending, raw)
        draft = self.state.pending_self_draft
        if draft is None:
            draft = self.state.pending_self_draft = PendingDraft(combined, manual=True)
        else:
            draft.text = combined
            draft.manual = True
            draft.revision += 1
            draft.confirm_status = 'ready'
        draft.correction = {}
        draft.report('processing')
        return raw, draft

    def _cleanup_dictation(self, raw):
        from word_settings import get_hot_words

        try:
            hot_words = [
                word for words in get_hot_words()['languages'].values()
                for word in words.get('custom', ())
            ]
        except Exception:
            hot_words = []
        return self_dictation.cleanup_dictation_text(raw, translator=self.state.translator, hot_words=hot_words)

    async def _finish_dictation(self, generation, staged, drain, restore):
        try:
            await self._complete_dictation(generation, staged, drain)
        finally:
            if restore is not None:
                await restore()

    async def _complete_dictation(self, generation, staged, drain):
        if drain is not None:
            try:
                await drain()
            except Exception:
                logger.warning('Could not drain the recognizer at dictation stop')
            with self._translate_ordering_lock:
                if generation != self._dictation_generation:
                    return
                staged = self._stage_dictation_locked()
        if staged is None:
            return
        raw, draft = staged
        try:
            cleaned, used_llm, _ = await asyncio.to_thread(self._cleanup_dictation, raw)
        except Exception:
            cleaned, used_llm = raw, False
        with self._translate_ordering_lock:
            if generation != self._dictation_generation:
                return
            if self.state.pending_self_draft is draft:
                if used_llm and cleaned != raw:
                    before = draft.text
                    draft.previous.append(before)
                    del draft.previous[:-20]
                    draft.text = join_source(self._dictation_saved_pending, cleaned)
                    draft.revision += 1
                    draft.report('applied', 'applied', before=before)
                else:
                    draft.report()
            self._reset_dictation_locked()

    def _match_pending(self, pending_id, revision):
        draft = self.state.pending_self_draft
        if (
            not self._closed and matches_version(draft, pending_id, revision)
            and (config.SELF_CONFIRM_BEFORE_SEND or draft.manual)
        ):
            return draft
        return None

    def edit_pending(self, op, *, text='', count=1, cursor=None, pending_id=None, revision=None):
        return self.edit_pending_draft(op, text=text, count=count, cursor=cursor, pending_id=pending_id,
                                       revision=revision)

    def edit_pending_draft(self, op, *, text='', count=1, cursor: int | None = None,
                           pending_id=None, revision=None):
        with self._translate_ordering_lock:
            draft = self.state.pending_self_draft
            if self._closed or self.dictation_status != 'idle' or self._confirming is not None or (
                (pending_id is not None or revision is not None)
                and not matches_version(draft, pending_id, revision)
            ):
                return False, 'stale'
            old_revision = draft.revision if draft else 0
            ok, result, new_cursor = apply_draft_edit(draft, op, text, count, cursor)
            if not ok:
                return False, result
            if result is not draft or (result and result.revision != old_revision):
                self._clear_continuation_locked()
            self.state.pending_self_draft = result
            if result is None:
                self._next_pending = None
                self._confirm_status = 'idle'
            return True, {**self.pending_payload(), 'cursor': new_cursor}

    def pending_action(self, action, pending_id, revision):
        with self._translate_ordering_lock:
            draft = self._match_pending(pending_id, revision)
            if draft is None or self.dictation_status != 'idle':
                return False
            if action == 'confirm':
                if not draft.text or self._confirming or draft.correction.get('status') in ('processing', 'waiting'):
                    return False
                ticket = (self._correction_serial, self._session_generation, self._config_signature())
                if not self._schedule_correction_work(self._confirm_pending, ticket, draft):
                    return False
                self._confirming = draft
            elif action == 'undo':
                if not undo_draft(draft):
                    return False
                self._clear_continuation_locked()
                return True
            self._clear_continuation_locked()
            self.state.pending_self_draft, self._next_pending = self._next_pending, None
            self._confirm_status = 'idle'
            return True

    @contextmanager
    def _confirm_guard(self, ticket, draft):
        with self._translate_ordering_lock:
            yield self._confirming is draft and self._final_config_is_current(ticket)

    async def _confirm_pending(self, ticket, draft):
        failure = 'translation_failed'
        delivered = False
        try:
            with self._confirm_guard(ticket, draft) as current:
                if not current:
                    return
            loop = asyncio.get_running_loop()
            source = await loop.run_in_executor(self.state.executor, self.state.language_detector.detect, draft.text)
            with self._confirm_guard(ticket, draft) as current:
                if not current:
                    return
                targets = self._final_targets(source['language'], require_secondary=True)
                plan = self._make_final_plan(source['language'], *targets)
            snapshot = await self._translate_snapshot(plan, draft.text)
            failure = self._translation_failure(plan, snapshot)
            if not failure:
                _, _, osc_text = self._format_final(plan, snapshot.text, snapshot.primary, snapshot.secondary)
                sent = await osc_manager.send_text(
                    osc_text, ongoing=False, guard=lambda: self._confirm_guard(ticket, draft),
                )
                if sent is False:
                    failure = 'send_failed'
                else:
                    delivered = True
                    with self._confirm_guard(ticket, draft) as current:
                        if current:
                            editable = EditableUtterance(draft.pending_id, ticket[1], plan, snapshot)
                            self._correction_serial += 1
                            self._correction_config = ticket[2]
                            self._editable = editable if config.SELF_CORRECTION_MODE != 'off' else None
                            self.state.subtitles_state.pop('self_correction', None)
                            self._publish_final(plan, snapshot)
                            self._confirm_status = 'sent'
                            self._record_revision_history(editable)
        except Exception:
            logger.exception('Confirmed self translation failed')
            if not delivered:
                failure = 'translation_failed'
        finally:
            with self._translate_ordering_lock:
                if self._confirming is draft:
                    self._confirming = None
                    if not delivered:
                        self._clear_continuation_locked()
                        self._next_pending = self.state.pending_self_draft
                        if self._next_pending and self._next_pending.correction.get('status') in ('processing', 'waiting'):
                            self._next_pending.revision += 1
                            self._next_pending.report('failed', 'unavailable')
                        draft.revision += 1
                        draft.confirm_status = failure or 'translation_failed'
                        self.state.pending_self_draft = draft

    def _append_pending_locked(self, text, glossary, original):
        draft = self._next_pending or self.state.pending_self_draft
        if draft is None:
            draft = self.state.pending_self_draft = PendingDraft(text)
            before = original
        else:
            previous_text = draft.text
            before = join_source(previous_text, original) if glossary else ''
            draft.text = join_source(draft.text, text)
            draft.previous = [join_source(previous, text) for previous in draft.previous]
            draft.revision += 1
            if not glossary:
                if draft.correction.get('diff') and draft.text.startswith(previous_text):
                    draft.correction = dict(draft.correction, diff=[
                        *draft.correction['diff'], {'op': 'equal', 'text': draft.text[len(previous_text):]},
                    ])
                draft.confirm_status = 'ready'
                if draft.correction.get('status') == 'applied':
                    draft.report('applied', draft.correction['message'])
                else:
                    draft.report()
                return
        draft.confirm_status = 'ready'
        draft.report('applied' if glossary else '', 'glossary' if glossary else '',
                     before=before if glossary else None, glossary=glossary)

    def _route_pending_correction(self, draft, text, ongoing, mode):
        pending = self._continuation if self._continuation_draft is draft else None
        if pending and time.monotonic() >= pending.deadline:
            self._expire_continuation_locked(pending)
            pending = None
        trigger = correction.match_trigger(text, draft.text, partial=ongoing) if mode != 'off' else None
        if not (trigger or pending):
            return False
        if ongoing:
            return True
        self._clear_continuation_locked()
        self._glossary_draft = ''
        if draft.correction.get('status') == 'processing':
            return True
        instruction = trigger.instruction if trigger else pending.append(text)
        strict = trigger.strict if trigger else pending.strict
        self._correction_config = self._config_signature()
        result = correction.resolve_rules(draft.text, instruction, allow_repeat=strict)
        if result.status == 'waiting':
            self._wait_for_continuation_locked(instruction, strict, draft=draft)
        elif result.status == 'applied':
            self._edit_pending_locked(draft, result.text)
        elif result.status == 'unmatched' and mode == 'rules_llm':
            draft.report('processing', 'processing')
            ticket = (self._correction_serial, self._session_generation, self._correction_config)
            if not self._schedule_correction_work(
                self._edit_pending_with_llm, ticket, draft.pending_id, draft.revision, draft.text, instruction,
            ):
                draft.report('failed', 'unavailable')
        else:
            draft.report('failed', result.message or 'unclear')
        return True

    @staticmethod
    def _edit_pending_locked(draft, text):
        before = draft.text
        draft.previous.append(before)
        draft.text = text
        draft.revision += 1
        draft.confirm_status = 'ready'
        draft.report('applied', 'applied', before=before)

    async def _edit_pending_with_llm(self, ticket, pending_id, revision, text, instruction):
        with self._translate_ordering_lock:
            if not self._match_pending(pending_id, revision) or not self._final_config_is_current(ticket):
                return
        try:
            result = await self._request_spoken_edit(
                self.state.translator, text, instruction, correction.Resolution('failed', message='unclear'),
            )
        except Exception:
            logger.exception('Pending spoken correction failed')
            result = correction.Resolution('failed', message='unavailable')
        with self._translate_ordering_lock:
            draft = self._match_pending(pending_id, revision)
            if not draft:
                return
            if not self._final_config_is_current(ticket):
                draft.report('failed', 'unavailable')
            elif result.status == 'applied':
                self._edit_pending_locked(draft, result.text)
            else:
                draft.report('failed', result.message or 'unclear')

    def resume_outputs(self) -> None:
        """识别重新开始/恢复时解除丢弃标志。"""
        self._discard_results = False

    def reopen_outputs(self) -> None:
        with self._translate_ordering_lock:
            self._closed = False
            self._reset_partial_translation_state()
            self._last_osc_typing_ongoing = False
            self.resume_outputs()

    @staticmethod
    def _normalize_lang(lang):
        """标准化语言代码"""
        return normalize_lang_code(lang)

    @staticmethod
    def _should_translate(source_lang: Optional[str], target_lang: Optional[str]) -> bool:
        """当目标语言有效且与源语言不同，才需要执行翻译。"""
        normalized_target = normalize_optional_language_code(target_lang)
        if normalized_target is None:
            return False
        return normalize_lang_code(source_lang) != normalize_lang_code(normalized_target)

    @staticmethod
    def _extract_streaming_segment(text: str) -> Optional[str]:
        """从识别文本中截取可用于流式翻译的片段"""
        if not text:
            return None

        punctuation_chars = ("。", "？", "！", "，", "、", ".", "?", "!", ",")
        for idx in range(len(text) - 1, -1, -1):
            if text[idx] in punctuation_chars:
                remainder = text[idx + 1:]
                if remainder and remainder.strip():
                    segment = text[:idx + 1].strip()
                    if segment:
                        return segment
        return None

    @staticmethod
    def _should_trigger_partial_translation(segment: Optional[str]) -> bool:
        if not segment:
            return False

        min_chars = max(0, int(getattr(config, 'MIN_PARTIAL_TRANSLATION_CHARS', 2)))
        normalized_segment = segment.strip().rstrip("。？！，、.?!,… ")
        return len(normalized_segment) >= min_chars

    @staticmethod
    def _has_error_text(text: Optional[str]) -> bool:
        return bool(text) and "[ERROR]" in str(text)

    @staticmethod
    def _resolve_smart_targets(self_language: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        primary_enabled = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
        secondary_enabled = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)

        if not primary_enabled and not secondary_enabled:
            return None, None

        from app_state import get_smart_selector
        selector = get_smart_selector()
        min_samples = getattr(config, 'SMART_TARGET_LANGUAGE_MIN_SAMPLES', 1)

        if len(selector._history) < min_samples:
            return None, None

        smart_targets = selector.select_target_language(self_language)

        primary = None
        secondary = None

        if primary_enabled and secondary_enabled:
            if smart_targets:
                primary = smart_targets[0]
            if len(smart_targets) > 1:
                secondary = smart_targets[1]
        elif primary_enabled:
            if smart_targets:
                primary = smart_targets[0]
        elif secondary_enabled:
            if smart_targets:
                secondary = smart_targets[0]

        return primary, secondary

    @staticmethod
    def _filter_error_lines_for_osc(
        default_display_text: Optional[str],
        primary_raw_text: Optional[str] = None,
        primary_display_text: Optional[str] = None,
        primary_language: Optional[str] = None,
        secondary_raw_text: Optional[str] = None,
        secondary_display_text: Optional[str] = None,
        secondary_language: Optional[str] = None,
    ) -> Optional[str]:
        if not default_display_text:
            return default_display_text
        if getattr(config, 'OSC_SEND_ERROR_MESSAGES', False):
            return default_display_text

        primary_has_error = VRChatRecognitionCallback._has_error_text(primary_raw_text)
        secondary_has_error = VRChatRecognitionCallback._has_error_text(secondary_raw_text)
        if not primary_has_error and not secondary_has_error:
            return default_display_text

        visible_lines = []
        visible_languages = []
        if primary_display_text and not primary_has_error:
            visible_lines.append(primary_display_text)
            visible_languages.append(primary_language)
        if secondary_display_text and not secondary_has_error:
            visible_lines.append(secondary_display_text)
            visible_languages.append(secondary_language)

        if len(visible_lines) >= 2:
            return build_dual_output_display(
                visible_lines[0],
                visible_lines[1],
                visible_languages[0],
                visible_languages[1],
            )
        if len(visible_lines) == 1:
            return build_dual_output_display(visible_lines[0], None)
        return None

    def _create_output_task(self, coroutine) -> None:
        if self._closed or (isinstance(self.state, AppState) and not self.state.accepting_runtime_work):
            coroutine.close()
            return
        task = asyncio.create_task(coroutine)
        if isinstance(self.state, AppState):
            self.state.track_runtime_task(task)

    def _cancel_partial_debounce(self) -> None:
        """取消尚未触发的流式翻译消抖定时器。"""

        def _cancel() -> None:
            if self._partial_debounce_handle is not None:
                self._partial_debounce_handle.cancel()
                self._partial_debounce_handle = None

        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(_cancel)
        else:
            _cancel()

    def _next_async_result_seq(self) -> int:
        """为异步翻译结果分配一个全局递增序号。"""
        with self._translate_ordering_lock:
            self._async_result_seq += 1
            return self._async_result_seq

    def _get_session_generation(self) -> int:
        with self._translate_ordering_lock:
            return self._session_generation

    def _is_session_generation_current(self, session_generation: int) -> bool:
        with self._translate_ordering_lock:
            return session_generation == self._session_generation

    @contextmanager
    def _auto_send_guard(self, generation):
        with self._translate_ordering_lock:
            yield generation == self._session_generation and config.SELF_CONFIRM_BEFORE_SEND is not True

    def _is_latest_partial_request(
        self,
        request_id: int,
        finalized_seq: int,
        final_output_version: int,
        session_generation: int,
    ) -> bool:
        with self._translate_ordering_lock:
            return (
                request_id == self._latest_partial_request_id
                and finalized_seq == self._finalized_seq
                and final_output_version == self._final_output_version
                and session_generation == self._session_generation
            )

    def _try_adopt_async_result(
        self, async_result_seq: int, session_generation: int, *, final: bool = False,
    ) -> bool:
        """final=True：终句只和更新的终句比先后，不会被下一句先回来的半句翻译顶掉。"""
        with self._translate_ordering_lock:
            if session_generation != self._session_generation:
                return False
            if final:
                if async_result_seq <= self._latest_applied_final_seq:
                    return False
                self._latest_applied_final_seq = async_result_seq
                self._latest_applied_async_result_seq = async_result_seq
                return True
            if async_result_seq <= self._latest_applied_async_result_seq:
                return False
            self._latest_applied_async_result_seq = async_result_seq
            return True

    def _is_async_result_current(
        self, async_result_seq: int, session_generation: int,
    ) -> bool:
        with self._translate_ordering_lock:
            return (
                session_generation == self._session_generation
                and async_result_seq == self._latest_applied_async_result_seq
            )

    def _reset_partial_translation_state(self) -> None:
        self.last_partial_translation = None
        self.last_partial_translation_secondary = None
        self.last_partial_source_segment = None
        self.pending_partial_segment = None
        self._latest_partial_request_id = 0

    def _schedule_partial_translation_with_debounce(
        self,
        segment,
        request_id,
        finalized_seq,
        final_output_version,
        async_result_seq,
        session_generation,
    ) -> None:
        """对流式翻译请求做消抖。"""
        if not self.loop:
            return

        debounce_ms = max(0, int(getattr(config, 'PARTIAL_TRANSLATION_DEBOUNCE_MS', 50)))
        debounce_seconds = debounce_ms / 1000.0

        def _dispatch() -> None:
            self._partial_debounce_handle = None
            if not self._is_latest_partial_request(
                request_id, finalized_seq, final_output_version, session_generation,
            ):
                return
            self._create_output_task(
                self._translate_partial_task(
                    segment,
                    request_id,
                    finalized_seq,
                    final_output_version,
                    async_result_seq,
                    session_generation,
                )
            )

        def _schedule() -> None:
            if self._partial_debounce_handle is not None:
                self._partial_debounce_handle.cancel()
            self._partial_debounce_handle = self.loop.call_later(
                debounce_seconds, _dispatch,
            )

        self.loop.call_soon_threadsafe(_schedule)

    def _schedule_final_translation_task(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        request_id: int,
        async_result_seq: int,
        session_generation: int,
    ) -> bool:
        if not self.loop:
            return False

        def _dispatch() -> None:
            self._create_output_task(
                self._translate_final_task(
                    text=text,
                    source_lang=source_lang,
                    normalized_source=normalized_source,
                    actual_target=actual_target,
                    actual_secondary_target=actual_secondary_target,
                    primary_should_translate=primary_should_translate,
                    secondary_should_translate=secondary_should_translate,
                    use_secondary_output=use_secondary_output,
                    previous_translation=previous_translation,
                    previous_translation_secondary=previous_translation_secondary,
                    previous_source_segment=previous_source_segment,
                    request_id=request_id,
                    async_result_seq=async_result_seq,
                    session_generation=session_generation,
                )
            )

        try:
            self.loop.call_soon_threadsafe(_dispatch)
            return True
        except RuntimeError:
            return False

    def _dispatch_final_translation_to_executor(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        async_result_seq: int,
        session_generation: int,
    ) -> None:
        """Non-blocking: run final translation in executor, post results to event loop.

        Used when ``_schedule_final_translation_task`` fails (event loop unavailable).
        The ASR callback returns immediately; translation happens in ``state.executor``.
        Display/OSC updates are posted to the event loop when it becomes available.
        """
        s = self.state

        def _translate_and_post() -> None:
            """Runs in executor thread — translation + history, then post to event loop."""
            try:
                if not self._is_session_generation_current(session_generation):
                    return

                # ── Translation (the slow part) ──────────────────────────
                secondary_translator = s.secondary_translator

                if use_secondary_output:
                    translated_text = text
                    secondary_translated_text = text
                    if primary_should_translate:
                        translated_text = translate_with_backend(
                            s.translator,
                            text, actual_target,
                            previous_translation,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    if secondary_should_translate and secondary_translator is not None:
                        secondary_translated_text = translate_with_backend(
                            secondary_translator,
                            text, actual_secondary_target,
                            previous_translation_secondary,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                else:
                    secondary_translated_text = None
                    if primary_should_translate:
                        translated_text = translate_with_backend(
                            s.translator,
                            text, actual_target,
                            previous_translation,
                            previous_source_segment, source_lang,
                            source_language=config.SOURCE_LANGUAGE,
                            context_prefix=_translation_context_prefix(),
                            record_history=False,
                        )
                    else:
                        translated_text = text

                if not self._is_session_generation_current(session_generation):
                    return

                # ── History recording (thread-safe) ─────────────────────
                if primary_should_translate and translated_text and not str(
                    translated_text,
                ).startswith("[ERROR]"):
                    s.translator.append_history_entry(
                        text, translated_text, actual_target,
                    )
                if (
                    use_secondary_output
                    and secondary_should_translate
                    and secondary_translated_text
                    and not str(secondary_translated_text).startswith("[ERROR]")
                    and secondary_translator is not None
                ):
                    secondary_translator.append_history_entry(
                        text, secondary_translated_text, actual_secondary_target,
                    )

                # ── Reverse translation ─────────────────────────────────
                reverse_text = None
                if primary_should_translate and config.ENABLE_REVERSE_TRANSLATION:
                    reverse_text = reverse_translation(
                        s.backwards_translator, translated_text,
                        actual_target, normalized_source,
                    )

                # ── Post results to event loop ──────────────────────────
                loop = self.loop
                if loop is not None:
                    try:
                        loop.call_soon_threadsafe(
                            lambda: asyncio.ensure_future(
                                self._apply_direct_translation_results(
                                    text=text,
                                    source_lang=source_lang,
                                    normalized_source=normalized_source,
                                    translated_text=translated_text,
                                    secondary_translated_text=secondary_translated_text,
                                    actual_target=actual_target,
                                    actual_secondary_target=actual_secondary_target,
                                    primary_should_translate=primary_should_translate,
                                    secondary_should_translate=secondary_should_translate,
                                    use_secondary_output=use_secondary_output,
                                    reverse_translated_text=reverse_text,
                                    async_result_seq=async_result_seq,
                                    session_generation=session_generation,
                                )
                            )
                        )
                    except RuntimeError:
                        pass
            except Exception:
                logger.exception("Translation executor dispatch failed")

        s.executor.submit(_translate_and_post)

    async def _apply_direct_translation_results(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        translated_text: str,
        secondary_translated_text: Optional[str],
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        reverse_translated_text: Optional[str],
        async_result_seq: int,
        session_generation: int,
    ) -> None:
        """Apply translation results on the event loop (display, subtitles, OSC).

        Counterpart to ``_dispatch_final_translation_to_executor``.
        Runs on the asyncio event loop after translation completes in the executor.
        """
        s = self.state
        try:
            if not self._is_session_generation_current(session_generation):
                return
            if not self._try_adopt_async_result(async_result_seq, session_generation, final=True):
                return

            plan = FinalPlan(
                source_lang, config.SOURCE_LANGUAGE, actual_target,
                actual_secondary_target if use_secondary_output else None,
                primary_should_translate, secondary_should_translate, None, None, None, False, '',
            )
            snapshot = FinalSnapshot(
                text, translated_text, secondary_translated_text, reverse_translated_text or '',
            )
            with self._translate_ordering_lock:
                if not self._is_async_result_current(async_result_seq, session_generation):
                    return
                osc_text = self._publish_final(plan, snapshot)
            if osc_text:
                await osc_manager.send_text(
                    osc_text, ongoing=False, guard=lambda: self._auto_send_guard(session_generation),
                )
        except Exception:
            logger.exception("Apply direct translation results failed")

    def on_session_started(self) -> None:
        logger.info('Speech recognizer session opened.')
        self._cancel_partial_debounce()
        with self._translate_ordering_lock:
            self._reset_partial_translation_state()
            self._discard_results = False
            self._final_output_version = 0
            self._final_translate_request_seq = 0
            self._last_osc_typing_ongoing = False
            self._glossary_draft = ''
        # 不递增 session_generation：VAD 每句话都会开新会话，递增会把上一句还在翻译中的结果作废
        # （接着说话时上一句就丢了）。要作废在途结果只走 discard_pending_outputs（快速开关麦两次）。

    def on_session_stopped(self) -> None:
        self._cancel_partial_debounce()
        self._last_osc_typing_ongoing = False
        with self._translate_ordering_lock:
            self._final_output_version += 1
        logger.info('Speech recognizer session closed.')

    def on_error(self, error: Exception) -> None:
        logger.error('Speech recognizer failed: %s', error)
        print(f'[ASR] 识别错误: {error}')
        from speech_recognizers.recognizer_factory import asr_auth_error_hint
        hint = asr_auth_error_hint(str(error))
        now = time.time()
        if hint and now - getattr(self, '_last_auth_hint_at', 0.0) > 30:
            self._last_auth_hint_at = now
            print(f'[ASR] {hint}')

    async def _translate_partial_task(
        self,
        segment,
        request_id,
        finalized_seq,
        final_output_version,
        async_result_seq,
        session_generation,
    ):
        """异步流式翻译任务"""
        s = self.state
        self._partial_inflight += 1
        self.translating_partial = True
        try:
            if not self._is_session_generation_current(session_generation):
                return
            detected_lang_info = s.language_detector.detect(segment)
            detected_lang = detected_lang_info['language']
            primary_enabled = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
            secondary_enabled = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)
            smart_primary, smart_secondary = self._resolve_smart_targets(detected_lang)

            if primary_enabled and smart_primary is not None:
                actual_target = smart_primary
            else:
                actual_target = resolve_output_target_language(detected_lang, config.TARGET_LANGUAGE)

            if secondary_enabled and smart_secondary is not None:
                actual_secondary_target = smart_secondary
            else:
                requested_secondary_target = normalize_optional_language_code(
                    getattr(config, 'SECONDARY_TARGET_LANGUAGE', None)
                )
                actual_secondary_target = resolve_output_target_language(
                    detected_lang, requested_secondary_target,
                )
            ensure_secondary_translator(s, actual_secondary_target, config_from_module(config))
            use_secondary_output = (
                actual_secondary_target is not None and s.secondary_translator is not None
            )

            primary_should_translate = self._should_translate(detected_lang, actual_target)
            secondary_should_translate = (
                use_secondary_output
                and self._should_translate(detected_lang, actual_secondary_target)
            )

            loop = asyncio.get_running_loop()
            primary_future = None
            secondary_future = None

            translated_text = segment
            secondary_translated_text = segment if use_secondary_output else None

            if primary_should_translate:
                primary_future = loop.run_in_executor(
                    s.executor,
                    lambda: s.translator.translate(
                        segment,
                        source_language='auto',
                        target_language=actual_target,
                        context_prefix=_translation_context_prefix(),
                        is_partial=True,
                        record_history=False,
                        previous_translation=self.last_partial_translation,
                    ),
                )

            secondary_translator = s.secondary_translator
            if use_secondary_output and secondary_should_translate and secondary_translator is not None:
                secondary_future = loop.run_in_executor(
                    s.executor,
                    lambda: secondary_translator.translate(
                        segment,
                        source_language='auto',
                        target_language=actual_secondary_target,
                        context_prefix=_translation_context_prefix(),
                        is_partial=True,
                        record_history=False,
                        previous_translation=self.last_partial_translation_secondary,
                    ),
                )

            if primary_future is not None:
                translated_text = await primary_future

            if secondary_future is not None:
                secondary_translated_text = await secondary_future

            raw_translated_text = translated_text
            raw_secondary_translated_text = secondary_translated_text

            if not self._is_latest_partial_request(
                request_id,
                finalized_seq,
                final_output_version,
                session_generation,
            ):
                return

            if not self._try_adopt_async_result(async_result_seq, session_generation):
                return

            if primary_should_translate and translated_text and not translated_text.startswith("[ERROR]"):
                self.last_partial_translation = translated_text
            elif primary_should_translate:
                translated_text = ""
            else:
                self.last_partial_translation = None
                translated_text = segment

            if (
                use_secondary_output
                and secondary_should_translate
                and secondary_translated_text
                and not secondary_translated_text.startswith("[ERROR]")
            ):
                self.last_partial_translation_secondary = secondary_translated_text
            elif use_secondary_output and secondary_should_translate:
                secondary_translated_text = ""
            else:
                self.last_partial_translation_secondary = None
                secondary_translated_text = segment if use_secondary_output else ""

            self.last_partial_source_segment = segment

            display_translation = get_display_translation_text(
                translated_text,
                actual_target if primary_should_translate else detected_lang,
            )
            translation_display = build_streaming_output_line(display_translation)
            current_original_display = (
                s.subtitles_state.get("original", "") or build_streaming_output_line(segment)
            )

            if use_secondary_output and actual_secondary_target is not None:
                secondary_display_translation = get_display_translation_text(
                    secondary_translated_text,
                    actual_secondary_target if secondary_should_translate else detected_lang,
                )
                secondary_translation_display = build_streaming_output_line(
                    secondary_display_translation,
                )
                display_text = build_dual_output_display(
                    translation_display,
                    secondary_translation_display,
                    actual_target,
                    actual_secondary_target,
                )
            else:
                show_tag = primary_should_translate and getattr(
                    config, 'SHOW_ORIGINAL_AND_LANG_TAG', True,
                )
                if show_tag:
                    display_text = build_tagged_translation_display(
                        language_code_for_osc_tag(detected_lang),
                        language_code_for_osc_tag(actual_target),
                        translation_display,
                        current_original_display,
                    )
                else:
                    display_text = translation_display

            osc_text = self._filter_error_lines_for_osc(
                display_text,
                primary_raw_text=raw_translated_text if primary_should_translate else None,
                primary_display_text=translation_display,
                primary_language=actual_target if primary_should_translate else detected_lang,
                secondary_raw_text=(
                    raw_secondary_translated_text
                    if use_secondary_output and secondary_should_translate
                    else None
                ),
                secondary_display_text=(
                    secondary_translation_display
                    if use_secondary_output and actual_secondary_target is not None
                    else None
                ),
                secondary_language=(
                    actual_secondary_target if secondary_should_translate else detected_lang
                ) if use_secondary_output and actual_secondary_target is not None else None,
            )

            current_reverse_trans = s.subtitles_state.get("reverse_translated", "")

            if not self._is_latest_partial_request(
                request_id,
                finalized_seq,
                final_output_version,
                session_generation,
            ) or not self._is_async_result_current(async_result_seq, session_generation):
                return

            if use_secondary_output and actual_secondary_target is not None:
                s.update_subtitles(
                    current_original_display,
                    f"{translation_display}\n{secondary_translation_display}",
                    True,
                    current_reverse_trans,
                )
            else:
                s.update_subtitles(
                    current_original_display,
                    translation_display,
                    True,
                    current_reverse_trans,
                )

            if not self._is_latest_partial_request(
                request_id,
                finalized_seq,
                final_output_version,
                session_generation,
            ) or not self._is_async_result_current(async_result_seq, session_generation):
                return

            if osc_text:
                await osc_manager.send_text(
                    osc_text, ongoing=True, guard=lambda: self._auto_send_guard(session_generation),
                )

        except Exception:
            pass
        finally:
            self._partial_inflight = max(0, self._partial_inflight - 1)
            self.translating_partial = self._partial_inflight > 0
            if self._is_latest_partial_request(
                request_id, finalized_seq, final_output_version, session_generation,
            ):
                self.pending_partial_segment = None

    async def _translate_final_task(
        self,
        *,
        text: str,
        source_lang: str,
        normalized_source: str,
        actual_target: Optional[str],
        actual_secondary_target: Optional[str],
        primary_should_translate: bool,
        secondary_should_translate: bool,
        use_secondary_output: bool,
        previous_translation: Optional[str],
        previous_translation_secondary: Optional[str],
        previous_source_segment: Optional[str],
        request_id: int,
        async_result_seq: int,
        session_generation: int,
    ) -> None:
        s = self.state
        try:
            if not self._is_session_generation_current(session_generation):
                return

            loop = asyncio.get_running_loop()
            translated_text = text
            secondary_translated_text = text if use_secondary_output else None

            primary_future = None
            secondary_future = None
            if primary_should_translate:
                primary_future = loop.run_in_executor(
                    s.executor,
                    lambda: translate_with_backend(
                        s.translator,
                        text,
                        actual_target,
                        previous_translation,
                        previous_source_segment,
                        source_lang,
                        source_language=config.SOURCE_LANGUAGE,
                        context_prefix=_translation_context_prefix(),
                        record_history=False,
                    ),
                )
            secondary_translator = s.secondary_translator
            if use_secondary_output and secondary_should_translate and secondary_translator is not None:
                secondary_future = loop.run_in_executor(
                    s.executor,
                    lambda: translate_with_backend(
                        secondary_translator,
                        text,
                        actual_secondary_target,
                        previous_translation_secondary,
                        previous_source_segment,
                        source_lang,
                        source_language=config.SOURCE_LANGUAGE,
                        context_prefix=_translation_context_prefix(),
                        record_history=False,
                    ),
                )

            if primary_future is not None:
                translated_text = await primary_future
            if secondary_future is not None:
                secondary_translated_text = await secondary_future

            if not self._is_session_generation_current(session_generation):
                return

            if not self._try_adopt_async_result(async_result_seq, session_generation, final=True):
                return

            if primary_should_translate and translated_text and not str(
                translated_text,
            ).startswith("[ERROR]"):
                s.translator.append_history_entry(text, translated_text, actual_target)
            if (
                use_secondary_output
                and secondary_should_translate
                and secondary_translated_text
                and not str(secondary_translated_text).startswith("[ERROR]")
            ):
                s.secondary_translator.append_history_entry(
                    text, secondary_translated_text, actual_secondary_target,
                )

            plan = FinalPlan(
                source_lang, config.SOURCE_LANGUAGE, actual_target,
                actual_secondary_target if use_secondary_output else None,
                primary_should_translate, secondary_should_translate, None, None, None, False, '',
            )
            snapshot = FinalSnapshot(text, translated_text, secondary_translated_text, '')
            with self._translate_ordering_lock:
                if not self._is_async_result_current(async_result_seq, session_generation):
                    return
                osc_text = self._publish_final(plan, snapshot)
            if osc_text:
                await osc_manager.send_text(
                    osc_text, ongoing=False, guard=lambda: self._auto_send_guard(session_generation),
                )

            if (
                primary_should_translate
                and config.ENABLE_REVERSE_TRANSLATION
                and self._is_async_result_current(async_result_seq, session_generation)
            ):
                reverse_translated_text = await loop.run_in_executor(
                    s.executor,
                    lambda: reverse_translation(
                        s.backwards_translator,
                        translated_text,
                        actual_target,
                        normalized_source,
                    ),
                )
                if (
                    reverse_translated_text is not None
                    and self._is_async_result_current(
                        async_result_seq, session_generation,
                    )
                ):
                    current_original = s.subtitles_state.get("original", "")
                    current_translated = s.subtitles_state.get("translated", "")
                    current_ongoing = s.subtitles_state.get("ongoing", False)
                    s.update_subtitles(
                        current_original,
                        current_translated,
                        current_ongoing,
                        str(reverse_translated_text),
                    )
        except Exception:
            logger.exception("Final translation task failed")


    def _schedule_correction_work(self, work, *args) -> bool:
        if self.loop is None or not self.loop.is_running():
            return False
        try:
            self.loop.call_soon_threadsafe(lambda: self._create_output_task(work(*args)))
            return True
        except RuntimeError:
            return False

    def _set_self_typing(self, typing: bool) -> None:
        if self.loop is None or not self.loop.is_running():
            osc_manager.set_typing_sync(typing)
            return
        if typing:
            generation = self._session_generation
            request = osc_manager.set_typing(True, guard=lambda: self._auto_send_guard(generation))
        else:
            request = osc_manager.set_typing(False)
        try:
            asyncio.run_coroutine_threadsafe(request, self.loop)
        except RuntimeError:
            request.close()

    def _correction_status(self, status, message, editable=None):
        snapshot = editable.snapshot if editable else None
        return {
            'utterance_id': editable.utterance_id if editable else None,
            'revision': editable.revision if editable else 0,
            'can_undo': bool(editable and editable.previous and not self._correction_busy),
            'status': status,
            'message': message,
            'diff': list(snapshot.diff) if snapshot else [],
            'glossary_applied': [
                {'from': old, 'to': new} for old, new in snapshot.glossary
            ] if snapshot else [],
        }

    def _report_correction_locked(self, status, message):
        self.state.subtitles_state['self_correction'] = self._correction_status(
            status, message, self._editable,
        )

    def _expire_continuation_locked(self, pending):
        if self._continuation is not pending:
            return
        draft = self._continuation_draft
        self._clear_continuation_locked()
        if draft is not None:
            draft.report()
            return
        editable = self._editable
        if editable and (editable.revision or editable.snapshot.glossary):
            message = 'applied' if editable.revision else 'glossary'
            self._report_correction_locked('applied', message)
        else:
            self.state.subtitles_state.pop('self_correction', None)

    def _wait_for_continuation_locked(self, instruction, strict, *, draft=None):
        self._clear_continuation_locked()
        pending = correction.Continuation(
            instruction, strict, time.monotonic() + correction.CONTINUATION_SECONDS,
        )
        self._continuation = pending
        self._continuation_draft = draft
        if draft is not None:
            draft.report('waiting', 'continue')
        else:
            self._report_correction_locked('waiting', 'continue')

        def expire():
            with self._translate_ordering_lock:
                self._expire_continuation_locked(pending)

        def schedule():
            with self._translate_ordering_lock:
                if self._continuation is pending:
                    delay = max(0, pending.deadline - time.monotonic())
                    self._continuation_timer = self.loop.call_later(delay, expire)

        if self.loop is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(schedule)

    def _route_self_correction(self, text, is_ongoing, mode, glossary_enabled, *, generation):
        """Return consumed, optional final ticket, and the ordinary ASR draft."""
        with self._translate_ordering_lock:
            if self._closed or self._discard_results or generation != self._session_generation:
                return True, None, ''
            self.invalidate_correction_if_config_changed()
            signature = self._config_signature()
            self._correction_config = signature
            current = self._editable
            pending = self._continuation
            if pending is not None and time.monotonic() >= pending.deadline:
                self._expire_continuation_locked(pending)
                pending = None
            trigger = None
            if mode in ('rules', 'rules_llm'):
                trigger = correction.match_trigger(
                    text, current.snapshot.text if current else '', partial=is_ongoing,
                )
            if trigger is None and pending is None:
                if is_ongoing:
                    if glossary_enabled:
                        self._glossary_draft = text
                    return False, None, ''
                draft = self._glossary_draft
                self._invalidate_correction_locked()
                ticket = (self._correction_serial, self._session_generation, signature)
                return False, ticket, draft

            self._finalized_seq += 1
            self._cancel_partial_debounce()
            self._reset_partial_translation_state()
            self._glossary_draft = ''
            if self._last_osc_typing_ongoing:
                self._last_osc_typing_ongoing = False
                # Invalidate already queued partial translations and clear typing.
                self._set_self_typing(False)
            if current and self.state.subtitles_state.get('ongoing'):
                original, translated, _ = self._format_final(
                    current.plan, current.snapshot.text, current.snapshot.primary,
                    current.snapshot.secondary,
                )
                self.state.update_subtitles(original, translated, False, current.snapshot.reverse)
            if is_ongoing:
                return True, None, ''
            self._clear_continuation_locked()
            if current is None:
                self._report_correction_locked('failed', 'no_current')
            elif self._correction_busy:
                self._report_correction_locked('processing', 'processing')
            else:
                instruction = trigger.instruction if trigger else pending.append(text)
                strict = trigger.strict if trigger else pending.strict
                result = correction.resolve_rules(current.snapshot.text, instruction, allow_repeat=strict)
                if result.status == 'waiting':
                    self._wait_for_continuation_locked(instruction, strict)
                elif result.status in ('applied', 'unmatched'):
                    ticket = (self._correction_serial, current.generation, signature)
                    self._correction_busy = True
                    self._report_correction_locked('processing', 'processing')
                    if not self._schedule_correction_work(
                        self._apply_spoken_edit, ticket, current, result, instruction, mode,
                    ):
                        self._correction_busy = False
                        self._report_correction_locked('failed', 'unavailable')
                else:
                    self._report_correction_locked('failed', result.message)
            return True, None, ''

    def _final_config_is_current(self, ticket):
        _, generation, signature = ticket
        return (
            not self._closed and generation == self._session_generation
            and signature == self._config_signature()
        )

    def _correction_is_current(self, ticket):
        return ticket[0] == self._correction_serial and self._final_config_is_current(ticket)

    @contextmanager
    def _final_send_guard(self, ticket, async_result_seq, *, revision=False):
        with self._translate_ordering_lock:
            yield (
                self._final_config_is_current(ticket)
                and async_result_seq == self._latest_applied_final_seq
                and (not revision or ticket[0] == self._correction_serial)
            )

    @staticmethod
    def _failed_translation(text):
        return not isinstance(text, str) or not text.strip() or '[ERROR]' in text

    async def _translate_snapshot(
        self, plan, text, *, previous=(None, None, None), exclude_id=None, revision_ticket=None,
    ):
        loop = asyncio.get_running_loop()
        draft_primary, draft_secondary, draft_source = previous
        source_language = plan.source_setting
        if (
            exclude_id and source_language in (None, '', 'auto')
            and plan.source and plan.source not in ('und', 'unknown', 'auto')
        ):
            source_language = plan.source

        async def translate(translator, target, draft, required):
            if not required:
                return text
            if translator is None:
                return '[ERROR] Translator unavailable'
            try:
                result = await loop.run_in_executor(
                    self.state.executor,
                    lambda: translate_with_backend(
                        translator, text, target, draft, draft_source, plan.source,
                        source_language=source_language,
                        context_prefix=plan.context_prefix,
                        record_history=False, exclude_utterance_id=exclude_id,
                    ),
                )
            except Exception:
                logger.exception('Self final translation failed')
                return '[ERROR] Translation failed'
            return result if isinstance(result, str) and result.strip() else '[ERROR] Empty translation'

        primary, secondary = await asyncio.gather(
            translate(plan.primary, plan.primary_target, draft_primary, plan.primary_required),
            translate(plan.secondary, plan.secondary_target, draft_secondary, plan.secondary_required),
        )
        if plan.secondary_target is None:
            secondary = None
        reverse = ''
        reverse_allowed = not self._failed_translation(primary)
        if revision_ticket is not None:
            with self._translate_ordering_lock:
                reverse_allowed = (
                    reverse_allowed and self._correction_is_current(revision_ticket)
                    and not (plan.secondary_required and self._failed_translation(secondary))
                )
        if plan.reverse_required and reverse_allowed:
            reverse = await loop.run_in_executor(
                self.state.executor,
                lambda: reverse_translation(
                    plan.backwards, primary, plan.primary_target, self._normalize_lang(plan.source),
                    record_history=False,
                ),
            )
        return FinalSnapshot(text, primary, secondary, reverse or '')

    def _translation_failure(self, plan, snapshot):
        if plan.primary_required and self._failed_translation(snapshot.primary):
            return 'primary_failed'
        if plan.secondary_required and self._failed_translation(snapshot.secondary):
            return 'secondary_failed'
        if plan.reverse_required and self._failed_translation(snapshot.reverse):
            return 'reverse_failed'
        return ''

    def _format_final(self, plan, text, primary, secondary):
        original = get_display_text(text, plan.source)
        if not (plan.primary_required or plan.secondary_required):
            return original, '', original
        primary_language = plan.primary_target if plan.primary_required else plan.source
        primary_display = get_display_translation_text(primary, primary_language)
        secondary_display = None
        if secondary is not None and plan.secondary_target is not None:
            secondary_language = plan.secondary_target if plan.secondary_required else plan.source
            secondary_display = get_display_translation_text(secondary, secondary_language)

        if secondary_display is not None:
            display = build_dual_output_display(
                primary_display, secondary_display, plan.primary_target, plan.secondary_target,
            )
            translated = f'{primary_display}\n{secondary_display}'
        else:
            translated = str(primary_display)
            if plan.primary_required and getattr(config, 'SHOW_ORIGINAL_AND_LANG_TAG', True):
                display = build_tagged_translation_display(
                    language_code_for_osc_tag(plan.source),
                    language_code_for_osc_tag(plan.primary_target), primary_display, original,
                )
            else:
                display = translated

        osc_text = self._filter_error_lines_for_osc(
            display, primary if plan.primary_required else None, primary_display, primary_language,
            secondary if plan.secondary_required else None, secondary_display, plan.secondary_target,
        )
        return original, translated, osc_text

    def _publish_final(self, plan, snapshot, status=None):
        original, translated, osc_text = self._format_final(
            plan, snapshot.text, snapshot.primary, snapshot.secondary,
        )
        subtitles = original, translated, False, snapshot.reverse
        if status is None:
            self.state.update_subtitles(*subtitles)
        else:
            self.state.update_subtitles(*subtitles, correction=status)
        _emit_self_result(
            text=snapshot.text, source_lang=plan.source, translated_text=snapshot.primary,
            actual_target=plan.primary_target, primary_should_translate=plan.primary_required,
            secondary_text=snapshot.secondary if plan.secondary_required else None,
            secondary_target=plan.secondary_target if plan.secondary_required else None,
            osc_text=osc_text,
        )
        return osc_text

    def _record_revision_history(self, utterance, *, replace=False):
        plan, snapshot = utterance.plan, utterance.snapshot
        for required, translator, target, translated in (
            (plan.primary_required, plan.primary, plan.primary_target, snapshot.primary),
            (plan.secondary_required, plan.secondary, plan.secondary_target, snapshot.secondary),
        ):
            if required and translator is not None and not self._failed_translation(translated):
                translator.append_history_entry(
                    snapshot.text, translated, target, utterance_id=utterance.utterance_id,
                    replace=replace,
                )

    async def _send_correctable_final(self, ticket, async_result_seq, osc_text, *, revision=False):
        if osc_text:
            await osc_manager.send_text(
                osc_text, ongoing=False,
                guard=lambda: self._final_send_guard(ticket, async_result_seq, revision=revision),
            )

    async def _process_correctable_final(
        self, ticket, async_result_seq, plan, text, previous, glossary, glossary_original, can_edit,
    ):
        with self._translate_ordering_lock:
            if not self._final_config_is_current(ticket):
                return
        snapshot = await self._translate_snapshot(plan, text, previous=previous)
        glossary_diff = ()
        if glossary:
            glossary_diff = tuple(correction.diff_tokens(
                get_display_text(glossary_original, plan.source), get_display_text(text, plan.source),
            ))
        snapshot = replace(snapshot, diff=glossary_diff, glossary=glossary)
        with self._translate_ordering_lock:
            if not self._final_config_is_current(ticket):
                return
            if not self._try_adopt_async_result(async_result_seq, ticket[1], final=True):
                return
            utterance = EditableUtterance(uuid4().hex, ticket[1], plan, snapshot)
            self._record_revision_history(utterance)
            latest_utterance = ticket[0] == self._correction_serial
            if latest_utterance and can_edit and not self._translation_failure(plan, snapshot):
                self._editable = utterance
            status = None
            if latest_utterance and glossary:
                status = self._correction_status('applied', 'glossary', utterance)
            osc_text = self._publish_final(plan, snapshot, status)
        await self._send_correctable_final(ticket, async_result_seq, osc_text)

    async def _request_spoken_edit(self, translator, text, instruction, fallback):
        api = getattr(translator, 'translation_api', None) or getattr(self.state, 'translation_api', None)
        request = getattr(api, 'request_correction_json', None)
        if api is None:
            request = correction_json_request(config_from_module(config))
        if not callable(request):
            return fallback
        try:
            loop = asyncio.get_running_loop()
            response = await asyncio.wait_for(
                loop.run_in_executor(self.state.executor, request, text, instruction),
                timeout=CORRECTION_JSON_TIMEOUT_SECONDS,
            )
            return correction.apply_llm_edit(text, response, instruction)
        except (asyncio.TimeoutError, TimeoutError):
            return correction.Resolution('failed', message='timeout')
        except Exception:
            return correction.Resolution('failed', message='invalid_response')

    async def _apply_spoken_edit(self, ticket, editable, result, instruction, mode):
        with self._translate_ordering_lock:
            if not self._correction_is_current(ticket):
                return
        try:
            if result.status == 'unmatched' and mode == 'rules_llm':
                result = await self._request_spoken_edit(
                    editable.plan.primary, editable.snapshot.text, instruction, result,
                )
            message = result.message
            snapshot = None
            if result.status == 'applied':
                with self._translate_ordering_lock:
                    if not self._correction_is_current(ticket):
                        return
                snapshot = await self._translate_snapshot(
                    editable.plan, result.text, exclude_id=editable.utterance_id, revision_ticket=ticket,
                )
                message = self._translation_failure(editable.plan, snapshot)
        except Exception:
            logger.exception('Spoken correction failed')
            message = 'unavailable'
            snapshot = None

        with self._translate_ordering_lock:
            if not self._correction_is_current(ticket):
                return
            self._correction_busy = False
            if snapshot is None or message:
                self._report_correction_locked('failed', message or 'unclear')
                return
            old = editable.snapshot
            editable.previous.append(old)
            osc_text, async_result_seq = self._commit_revision_locked(
                ticket, editable, replace(snapshot, glossary=old.glossary), 'applied',
            )
        await self._send_correctable_final(ticket, async_result_seq, osc_text, revision=True)

    def _commit_revision_locked(self, ticket, editable, snapshot, message):
        plan = editable.plan
        old = get_display_text(editable.snapshot.text, plan.source)
        new = get_display_text(snapshot.text, plan.source)
        editable.snapshot = replace(snapshot, diff=tuple(correction.diff_tokens(old, new)))
        editable.revision += 1
        async_result_seq = self._next_async_result_seq()
        self._try_adopt_async_result(async_result_seq, ticket[1], final=True)
        self._record_revision_history(editable, replace=True)
        status = self._correction_status('applied', message, editable)
        osc_text = self._publish_final(plan, editable.snapshot, status)
        return osc_text, async_result_seq

    async def undo_correction(self, utterance_id, revision):
        with self._translate_ordering_lock:
            self.invalidate_correction_if_config_changed()
            editable = self._editable
            if (
                self._closed or self._correction_busy or editable is None
                or editable.utterance_id != utterance_id or editable.revision != revision
                or not editable.previous
            ):
                return False
            ticket = (self._correction_serial, editable.generation, self._correction_config)
            if not self._correction_is_current(ticket):
                return False
            self._clear_continuation_locked()
            self._finalized_seq += 1
            self._cancel_partial_debounce()
            self._reset_partial_translation_state()
            snapshot = editable.previous.pop()
            osc_text, async_result_seq = self._commit_revision_locked(ticket, editable, snapshot, 'undone')
        await self._send_correctable_final(ticket, async_result_seq, osc_text, revision=True)
        return True



    @staticmethod
    def _fix_glossary(text, draft):
        from word_settings import get_hot_words

        try:
            terms = [
                word for language, words in get_hot_words()['languages'].items()
                if language.lower().startswith('zh') for word in words.get('custom', ())
            ]
            if terms:
                return correction.glossary_fix(text, draft=draft, terms=terms)
        except Exception:
            logger.exception('Local ASR glossary correction failed')
        return text, ()

    def _handle_confirm_recognition(self, text, ongoing, mode, glossary_enabled, generation):
        import plugin_manager

        with self._translate_ordering_lock:
            if (
                self._closed or self._discard_results or generation != self._session_generation
                or self.state.current_asr_backend == 'custom_audio'
            ):
                return
            draft = self.state.pending_self_draft
            if draft is not None:
                if self._route_pending_correction(draft, text, ongoing, mode):
                    return
            elif mode != 'off' and (
                self._continuation or correction.match_trigger(
                    text, self._editable.snapshot.text if self._editable else '', partial=ongoing,
                )
            ):
                self._route_self_correction(text, ongoing, mode, glossary_enabled, generation=generation)
                return
            if ongoing:
                if glossary_enabled:
                    self._glossary_draft = text
                return
            partial, self._glossary_draft = self._glossary_draft, ''
        original = text
        glossary = ()
        if glossary_enabled:
            text, glossary = self._fix_glossary(text, partial)
        text = plugin_manager.filter_source(text).strip()
        if text:
            with self._translate_ordering_lock:
                if generation == self._session_generation:
                    self._clear_continuation_locked()
                    self._append_pending_locked(text, glossary, original)

    def _final_targets(self, source_lang, *, require_secondary=False):
        s = self.state
        actual_target = actual_secondary_target = None
        primary_required = secondary_required = use_secondary = False
        if config.ENABLE_TRANSLATION:
            primary_smart = getattr(config, 'SMART_TARGET_PRIMARY_ENABLED', False)
            secondary_smart = getattr(config, 'SMART_TARGET_SECONDARY_ENABLED', False)
            smart_primary, smart_secondary = self._resolve_smart_targets(source_lang)
            actual_target = (
                smart_primary if primary_smart and smart_primary is not None
                else resolve_output_target_language(source_lang, config.TARGET_LANGUAGE)
            )
            secondary_setting = normalize_optional_language_code(
                getattr(config, 'SECONDARY_TARGET_LANGUAGE', None),
            )
            actual_secondary_target = (
                smart_secondary if secondary_smart and smart_secondary is not None
                else resolve_output_target_language(source_lang, secondary_setting)
            )
            ensure_secondary_translator(s, actual_secondary_target, config_from_module(config))
            use_secondary = actual_secondary_target is not None and (
                s.secondary_translator is not None or require_secondary
            )
            primary_required = self._should_translate(source_lang, actual_target)
            secondary_required = use_secondary and self._should_translate(source_lang, actual_secondary_target)
        return actual_target, actual_secondary_target if use_secondary else None, primary_required, secondary_required

    def _make_final_plan(self, source_lang, actual_target, secondary_target, primary_required, secondary_required):
        state = self.state
        return FinalPlan(
            source_lang, config.SOURCE_LANGUAGE, actual_target, secondary_target,
            primary_required, secondary_required, state.translator, state.secondary_translator,
            state.backwards_translator, bool(primary_required and config.ENABLE_REVERSE_TRANSLATION),
            _translation_context_prefix() if primary_required or secondary_required else '',
        )

    def on_result(self, event: RecognitionEvent) -> None:
        text = str(event.text or '').strip()
        with self._translate_ordering_lock:
            if self._closed:
                return
            if self.dictation_status == 'listening' or self._dictation_draining:
                if event.is_final:
                    if text:
                        self._dictation_parts.append(text)
                    self._dictation_partial = ''
                else:
                    self._dictation_partial = text
                return
            if self.dictation_status == 'thinking':
                return
            session_generation = self._session_generation
        # Discard callbacks arriving within the double-mute withdrawal window.
        if self._discard_results:
            if time.monotonic() < self._discard_deadline:
                return
            self._discard_results = False

        s = self.state
        if not text:
            return
        is_ongoing = not event.is_final
        correction_mode = getattr(config, 'SELF_CORRECTION_MODE', 'off')
        glossary_enabled = getattr(config, 'SELF_ASR_GLOSSARY_FIX_ENABLED', False) is True
        if config.SELF_CONFIRM_BEFORE_SEND is True:
            self._handle_confirm_recognition(text, is_ongoing, correction_mode, glossary_enabled, session_generation)
            return
        async_result_seq = self._next_async_result_seq() if not is_ongoing else None
        ticket = None
        glossary, glossary_original = (), ''
        if (
            (correction_mode in ('rules', 'rules_llm') or glossary_enabled)
            and s.current_asr_backend != 'custom_audio'
        ):
            consumed, ticket, draft = self._route_self_correction(
                text, is_ongoing, correction_mode, glossary_enabled, generation=session_generation,
            )
            if consumed:
                return
            if not is_ongoing and glossary_enabled:
                fixed, fixes = self._fix_glossary(text, draft)
                if fixes:
                    glossary = tuple(fixes)
                    glossary_original = text
                    text = fixed
            if correction_mode == 'off' and not glossary:
                ticket = None

        import plugin_manager

        if is_ongoing:
            if not plugin_manager.filter_partial_source(text).strip():
                return
            self._handle_partial_result(text, session_generation)
            return

        self._last_osc_typing_ongoing = False
        text = plugin_manager.filter_source(text).strip()
        if not text:
            with self._translate_ordering_lock:
                if session_generation == self._session_generation:
                    osc_manager.set_typing_sync(False)
            return

        session_generation = ticket[1] if ticket else session_generation
        source_lang = s.language_detector.detect(text)['language']
        actual_target, actual_secondary_target, primary_required, secondary_required = self._final_targets(source_lang)
        use_secondary = actual_secondary_target is not None

        with self._translate_ordering_lock:
            if not self._is_session_generation_current(session_generation):
                return
            if ticket is not None and not self._final_config_is_current(ticket):
                return
            self._finalized_seq += 1
            self._final_output_version += 1
            self._cancel_partial_debounce()
            previous = (
                self.last_partial_translation, self.last_partial_translation_secondary,
                self.last_partial_source_segment,
            )
            self._reset_partial_translation_state()

        if ticket is not None:
            plan = self._make_final_plan(
                source_lang, actual_target, actual_secondary_target, primary_required, secondary_required,
            )
            if self._schedule_correction_work(
                self._process_correctable_final, ticket, async_result_seq, plan, text,
                (None, None, None) if glossary else previous, glossary, glossary_original,
                correction_mode in ('rules', 'rules_llm'),
            ):
                return

        if primary_required or secondary_required:
            print(f'原文：{text} [{source_lang}]')
            print(f'[耗时] ASR终句已到，进入翻译 api={getattr(config, "TRANSLATION_API_TYPE", "?")} partial={getattr(config, "TRANSLATE_PARTIAL_RESULTS", False)}')
            with self._translate_ordering_lock:
                self._final_translate_request_seq += 1
                request_id = self._final_translate_request_seq
            args = dict(
                text=text,
                source_lang=source_lang,
                normalized_source=self._normalize_lang(source_lang),
                actual_target=actual_target,
                actual_secondary_target=actual_secondary_target,
                primary_should_translate=primary_required,
                secondary_should_translate=secondary_required,
                use_secondary_output=use_secondary,
                previous_translation=previous[0],
                previous_translation_secondary=previous[1],
                previous_source_segment=previous[2],
                async_result_seq=async_result_seq,
                session_generation=session_generation,
            )
            if not self._schedule_final_translation_task(request_id=request_id, **args):
                self._dispatch_final_translation_to_executor(**args)
            return

        with self._translate_ordering_lock:
            if not self._try_adopt_async_result(async_result_seq, session_generation, final=True):
                return
            plan = FinalPlan(
                source_lang, config.SOURCE_LANGUAGE, actual_target, None,
                False, False, None, None, None, False, '',
            )
            display = self._publish_final(plan, FinalSnapshot(text, text, None, ''))
            if display:
                print(f'识别：{display}')
                osc_manager.send_text_sync(display, ongoing=False)

    def _handle_partial_result(self, text, generation=None):
        s = self.state
        with self._translate_ordering_lock:
            if (
                self._closed or self._discard_results or self.dictation_status != 'idle'
                or config.SELF_CONFIRM_BEFORE_SEND is True
                or (generation is not None and generation != self._session_generation)
            ):
                return
            started = not self._last_osc_typing_ongoing
            self._last_osc_typing_ongoing = True
            print(f'部分：{text}', end='\r')
            display = get_display_text(text)
            s.update_subtitles(
                display, s.subtitles_state.get('translated', ''), True,
                s.subtitles_state.get('reverse_translated', ''),
            )

            if config.ENABLE_TRANSLATION and getattr(config, 'TRANSLATE_PARTIAL_RESULTS', False):
                segment = self._extract_streaming_segment(text)
                if (
                    self._should_trigger_partial_translation(segment)
                    and segment != self.last_partial_source_segment
                    and segment != self.pending_partial_segment
                    and self.loop
                ):
                    self._partial_request_seq += 1
                    request_id = self._partial_request_seq
                    self._latest_partial_request_id = request_id
                    self.pending_partial_segment = segment
                    self._schedule_partial_translation_with_debounce(
                        segment, request_id, self._finalized_seq, self._final_output_version,
                        self._next_async_result_seq(), self._session_generation,
                    )

            if display and should_output_partial_results(s.current_asr_backend):
                osc_manager.send_text_sync(display, ongoing=True)
            elif started:
                self._set_self_typing(True)
