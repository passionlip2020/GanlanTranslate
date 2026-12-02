"""Versioned source text awaiting explicit self-translation confirmation."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
from threading import RLock, Thread
from types import SimpleNamespace
from unicodedata import east_asian_width
from uuid import uuid4

import config
from self_correction import diff_tokens
from shared.draft_edit import edit_source

logger = logging.getLogger(__name__)


def supported(state=None):
    callback = getattr(state, 'recognition_callback', None)
    backend = getattr(state, 'current_asr_backend', None) if callback else None
    return backend != 'custom_audio' and config.PREFERRED_ASR_BACKEND != 'custom_audio'


def join_source(left, right):
    left, right = left.rstrip(), right.lstrip()
    if not left or not right:
        return left + right
    a, b = left[-1], right[0]
    tight = (
        east_asian_width(a) in 'WF' or east_asian_width(b) in 'WF'
        or a in '([{“‘' or b in ',.;:!?%)]}’”'
    )
    return left + ('' if tight else ' ') + right


@dataclass
class PendingDraft:
    text: str
    pending_id: str = field(default_factory=lambda: uuid4().hex)
    revision: int = 1
    correction: dict = field(default_factory=dict)
    previous: list[str] = field(default_factory=list)
    confirm_status: str = 'ready'
    manual: bool = False

    def report(self, status='', message='', *, before=None, glossary=None):
        previous = self.correction
        self.correction = {
            'status': status,
            'message': message,
            'can_undo': bool(self.previous) and status != 'processing',
            'diff': diff_tokens(before, self.text) if before is not None else previous.get('diff', []),
            'glossary_applied': (
                [{'from': old, 'to': new} for old, new in glossary]
                if glossary is not None else previous.get('glossary_applied', [])
            ),
        }


def draft_payload(draft, confirming=None, status='idle'):
    shown = draft or confirming
    return {
        'pending': shown.text if shown else '',
        'pending_id': draft.pending_id if draft else None,
        'pending_revision': draft.revision if draft else 0,
        'pending_correction': shown.correction if shown else {},
        'pending_manual': bool(shown.manual) if shown else False,
        'confirm_status': 'sending' if confirming else (draft.confirm_status if draft else status),
    }


def matches_version(draft, pending_id, revision):
    return draft is not None and (draft.pending_id, draft.revision) == (pending_id, revision)


def apply_draft_edit(draft, op, text, count, cursor=None):
    """Apply a keyboard operation while the caller holds its draft lock."""
    if op in ('append', 'insert', 'replace'):
        if not isinstance(text, str) or (op != 'replace' and not text):
            return False, 'invalid_request', None
        if not text:
            return True, None, 0
    elif op == 'backspace':
        if type(count) is not int or count < 1:
            return False, 'invalid_request', None
        if draft is None:
            return False, 'stale', None
    elif op == 'clear':
        return True, None, 0
    else:
        return False, 'invalid_request', None
    old_text = draft.text if draft else ''
    updated, new_cursor = edit_source(old_text, op, text, count, cursor)
    if draft is None:
        return True, PendingDraft(updated, manual=True), new_cursor
    if updated == old_text and op == 'backspace':
        return True, draft, new_cursor
    if old_text and updated != old_text:
        draft.previous.append(old_text)
        del draft.previous[:-20]
    draft.text = updated
    if not updated and cursor is None:
        return True, None, new_cursor
    draft.manual = True
    draft.revision += 1
    draft.confirm_status = 'ready'
    draft.correction = {}
    draft.report()
    return True, draft, new_cursor


def undo_draft(draft):
    if not draft.correction.get('can_undo'):
        return False
    before, draft.text = draft.text, draft.previous.pop()
    draft.revision += 1
    draft.report('applied', 'undone', before=before)
    return True


class StandaloneDraftController:
    """Own keyboard drafts while there is no self-recognition callback."""

    def __init__(self):
        self._lock = RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._draft = self._confirming = None
            self._status = 'idle'
            self._detector = self._detector_type = None

    def pending_payload(self):
        with self._lock:
            return draft_payload(self._draft, self._confirming, self._status)

    def edit_pending(self, op, *, text='', count=1, cursor=None, pending_id=None, revision=None):
        with self._lock:
            if self._confirming is not None or (
                (pending_id is not None or revision is not None)
                and not matches_version(self._draft, pending_id, revision)
            ):
                return False, 'stale'
            ok, result, new_cursor = apply_draft_edit(self._draft, op, text, count, cursor)
            if not ok:
                return False, result
            self._draft = result
            self._status = 'idle'
            return True, {**self.pending_payload(), 'cursor': new_cursor}

    def pending_action(self, action, pending_id, revision):
        from app_state import get_state

        with self._lock:
            draft = self._draft
            if self._confirming is not None or not matches_version(draft, pending_id, revision):
                return False
            if action == 'undo':
                return undo_draft(draft)
            if action == 'clear':
                self._draft = None
                self._status = 'idle'
                return True
            if action != 'confirm':
                return False
            if not draft.text:
                return False
            state = get_state()
            if getattr(state, 'recognition_callback', None) is not None:
                return False
            loop = getattr(state, 'main_loop', None)
            self._draft, self._confirming = None, draft
            if loop is not None and loop.is_running():
                work = self._confirm(draft, state)
                try:
                    asyncio.run_coroutine_threadsafe(work, loop)
                    return True
                except RuntimeError:
                    work.close()
            try:
                Thread(target=self._confirm_in_thread, args=(draft, state),
                       name='standalone-draft-confirm', daemon=True).start()
            except RuntimeError:
                self._draft, self._confirming = draft, None
                return False
            return True

    def _confirm_in_thread(self, draft, state):
        asyncio.run(self._confirm(draft, state))

    def _translate(self, draft, state):
        import main
        from streaming_translation import config_from_module, reinitialize_translator, translate_with_backend
        from text_processor import (
            build_tagged_translation_display, get_display_text, get_display_translation_text,
            language_code_for_osc_tag, normalize_lang_code, resolve_output_target_language,
        )

        detector_type = config.LANGUAGE_DETECTOR_TYPE
        with self._lock:
            detector = self._detector if self._detector_type == detector_type else None
        if detector is None:
            detector = main._create_language_detector()
            with self._lock:
                if self._confirming is draft:
                    self._detector, self._detector_type = detector, detector_type
        text = draft.text
        source = detector.detect(text)['language']
        original = get_display_text(text, source)
        target = resolve_output_target_language(source, config.TARGET_LANGUAGE)
        if not config.ENABLE_TRANSLATION or not target or normalize_lang_code(source) == normalize_lang_code(target):
            return original, '', original
        translator = getattr(state, 'translator', None)
        if translator is None:
            translation_state = SimpleNamespace()
            reinitialize_translator(translation_state, config_from_module(config))
            translator = translation_state.translator
        result = translate_with_backend(
            translator, text, target, detected_source_language=source,
            source_language=config.SOURCE_LANGUAGE, record_history=False, include_history=False,
        )
        if not isinstance(result, str) or not result.strip() or '[ERROR]' in result:
            raise ValueError('Translation failed')
        translated = get_display_translation_text(result, target)
        osc_text = translated
        if config.SHOW_ORIGINAL_AND_LANG_TAG:
            osc_text = build_tagged_translation_display(
                language_code_for_osc_tag(source), language_code_for_osc_tag(target), translated, original,
            )
        return original, translated, osc_text

    @contextmanager
    def _confirm_guard(self, draft):
        from app_state import get_state

        with self._lock:
            if getattr(get_state(), 'recognition_callback', None) is not None:
                self.reset()
            yield self._confirming is draft

    async def _confirm(self, draft, state):
        failure = 'translation_failed'
        try:
            import main
            from osc_manager import osc_manager

            with self._confirm_guard(draft) as current:
                if not current:
                    return
            original, translated, osc_text = await asyncio.to_thread(self._translate, draft, state)
            with self._confirm_guard(draft) as current:
                if not current:
                    return
            failure = 'send_failed'
            sent = await osc_manager.send_text(
                osc_text, ongoing=False, guard=lambda: self._confirm_guard(draft),
            )
            if sent is not False:
                failure = ''
                with self._confirm_guard(draft) as current:
                    if current:
                        main.update_subtitles(original, translated, False)
        except Exception:
            logger.warning('Standalone draft confirmation failed (%s)', failure or 'subtitles')
        finally:
            with self._lock:
                if self._confirming is draft:
                    self._confirming = None
                    if failure:
                        draft.revision += 1
                        draft.confirm_status = failure
                        self._draft = draft
                    else:
                        self._status = 'sent'


standalone = StandaloneDraftController()


def controller(state):
    callback = getattr(state, 'recognition_callback', None)
    if callback is not None:
        standalone.reset()
        return callback
    return standalone


def payload(state):
    return {
        'self_confirm_mode': config.SELF_CONFIRM_BEFORE_SEND,
        'self_confirm_supported': supported(state),
        'self': controller(state).pending_payload(),
    }
