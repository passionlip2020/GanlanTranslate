import asyncio
import json
import time
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import config
import main
import self_dictation
from speech_recognizers.local_speech_recognizer import LocalSpeechRecognizer
from ui import app as web
from vr_overlay import render
from vr_overlay.link import MainLink
import vr_bridge
from test_self_correction import chatbox, emit, eventually, runtime


@pytest.fixture(autouse=True)
def disable_voice_confirmation(monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)


@pytest.mark.parametrize('op,text,count,cursor,expected,new_cursor', [
    ('insert', '🙂', 1, 0, '🙂abcd', 1),
    ('insert', '🙂', 1, 2, 'ab🙂cd', 3),
    ('insert', 'x', 1, 4, 'abcdx', 5),
    ('insert', 'x', 1, 99, 'abcdx', 5),
    ('insert', 'x', 1, -4, 'xabcd', 1),
    ('insert', 'x', 1, None, 'abcdx', 5),
    ('append', 'x', 1, 1, 'axbcd', 2),
    ('backspace', '', 1, 2, 'acd', 1),
    ('backspace', '', 3, 3, 'd', 0),
    ('backspace', '', 1, 0, 'abcd', 0),
    ('backspace', '', 1, None, 'abc', 3),
    ('backspace', '', 5, 4, '', 0),
])
def test_cursor_edit_and_undo(runtime, op, text, count, cursor, expected, new_cursor):
    callback = runtime.callback
    _, original = callback.edit_pending_draft('replace', text='abcd')
    ok, edited = callback.edit_pending_draft(op, text=text, count=count, cursor=cursor)
    assert ok
    assert (edited['pending'], edited['cursor']) == (expected, new_cursor)
    if expected == 'abcd':
        assert edited['pending_revision'] == original['pending_revision']
        assert runtime.state.pending_self_draft.previous == []
    else:
        assert edited['pending_correction']['can_undo']
        assert callback.pending_action('undo', edited['pending_id'], edited['pending_revision'])
        assert callback.pending_payload()['pending'] == 'abcd'


def test_http_cursor_edits(runtime):
    client = web.app.test_client()
    edit = '/api/self-confirm/edit'
    assert client.post(edit, json={'op': 'replace', 'text': 'A🙂C'}).status_code == 200
    response = client.post(edit, json={'op': 'insert', 'text': 'B', 'cursor': 2})
    assert response.status_code == 200
    assert response.json['self']['pending'] == 'A🙂BC'
    assert response.json['cursor'] == 3
    response = client.post(edit, json={'op': 'backspace', 'cursor': 2})
    assert response.status_code == 200
    assert response.json['self']['pending'] == 'ABC'
    assert response.json['cursor'] == 1
    for cursor in (-1, True, 1.0, '1', [], {}):
        assert client.post(edit, json={'op': 'backspace', 'cursor': cursor}).status_code == 400
    assert client.post(edit, json={'op': 'backspace', 'cursor': None}).json['self']['pending'] == 'AB'


def test_overlay_cursor_preview_reconciles_with_http_and_udp(monkeypatch):
    link = MainLink(udp_port=0)
    initial = {'pending': 'abcd', 'pending_id': 'a' * 32, 'pending_revision': 1}
    link._receive_payload({'self_action_at': 1, 'self': initial})
    link.hello_ok_at = time.time()
    bodies = []
    completed = Event()

    def request(path, body, **_):
        bodies.append(body)
        assert path == '/api/self-confirm/edit'
        if len(bodies) == 1:
            fields = {**initial, 'pending': 'ab🙂cd', 'pending_revision': 2}
            link._receive_payload({'self_action_at': 2, 'self': fields})
            assert link.snapshot()['self']['pending'] == 'ab🙂d'
            return True, {'self_action_at': 2, 'self': fields, 'cursor': 3}
        fields = {**initial, 'pending': 'ab🙂d', 'pending_revision': 3}
        completed.set()
        return True, {'self_action_at': 3, 'self': fields, 'cursor': 3}

    monkeypatch.setattr(link, 'request', request)
    worker = Thread(target=link._self_action_loop, daemon=True)
    try:
        link.self_confirm_edit('insert', text='🙂', cursor=2)
        assert link.snapshot()['self']['pending'] == 'ab🙂cd'
        link.self_confirm_edit('backspace', count=1, cursor=4)
        assert link.snapshot()['self']['pending'] == 'ab🙂d'
        assert link.snapshot()['self']['cursor'] == 3
        worker.start()
        assert completed.wait(3)
        assert bodies == [{'op': 'insert', 'text': '🙂', 'cursor': 2},
                          {'op': 'backspace', 'count': 1, 'cursor': 4}]
    finally:
        link.stop()
        if worker.ident is not None:
            worker.join(2)
    assert link.snapshot()['self']['pending_revision'] == 3


def test_dictation_collects_paused_finals_and_undo_restores_joined_raw(runtime, monkeypatch):
    callback = runtime.callback
    release, called = Event(), Event()
    raw = '嗯明天中午不对后天晚上一起吃饭'

    def cleanup(text, **kwargs):
        called.set()
        assert release.wait(3)
        return '后天晚上一起吃饭。', True, 'applied'

    clean = Mock(side_effect=cleanup)
    monkeypatch.setattr(self_dictation, 'cleanup_dictation_text', clean)

    async def run():
        callback.loop = asyncio.get_running_loop()
        callback.edit_pending_draft('replace', text='安排：')
        assert callback.start_dictation()['dictation_status'] == 'listening'
        emit(runtime, '嗯明天', final=False)
        assert callback.pending_payload()['dictation_preview'] == '嗯明天'
        emit(runtime, '嗯明天中午')
        await asyncio.sleep(0)
        assert callback.start_dictation()['dictation_preview'] == '嗯明天中午'
        emit(runtime, '不对后天晚上')
        await asyncio.sleep(0)
        emit(runtime, '一起吃饭', final=False)
        fields = callback.pending_payload()
        assert fields['dictation_preview'] == raw
        assert fields['pending'] == '安排：'
        assert json.loads(vr_bridge._encode(web._vr_payload()))['self']['dictation_preview'] == raw
        clean.assert_not_called()
        stopped = callback.stop_dictation()
        assert stopped['dictation_status'] == 'thinking'
        assert stopped['pending'] == '安排：' + raw
        assert callback.stop_dictation()['dictation_status'] == 'thinking'
        assert await asyncio.to_thread(called.wait, 2)
        assert chatbox(runtime) == []
        assert runtime.state.translation_api.calls == []
        release.set()
        await eventually(lambda: callback.dictation_status == 'idle')
        clean.assert_called_once()
        assert clean.call_args.args == (raw,)
        draft = runtime.state.pending_self_draft
        assert draft.text == '安排：后天晚上一起吃饭。'
        assert draft.previous == ['安排：' + raw]
        assert draft.correction['status'] == 'applied'
        assert callback.pending_action('undo', draft.pending_id, draft.revision)
        assert callback.pending_payload()['pending'] == '安排：' + raw
        assert chatbox(runtime) == []

    try:
        asyncio.run(run())
    finally:
        release.set()


@pytest.mark.parametrize('fault,note', [
    (TimeoutError(), 'timeout'), (RuntimeError(), 'unavailable'),
    ('', 'invalid_output'), ('x' * 100, 'invalid_output'), (None, 'unconfigured'),
])
def test_dictation_fallback_preserves_raw(runtime, monkeypatch, fault, note):
    monkeypatch.setattr(config, 'TRANSLATION_API_TYPE', 'openrouter')
    monkeypatch.setattr(self_dictation, 'is_model_ready', lambda *_: False)
    cloud = Mock(side_effect=fault) if isinstance(fault, Exception) else Mock(return_value=fault)
    monkeypatch.setattr(self_dictation, 'dictation_chat_request', lambda _: cloud if fault is not None else None)
    raw = 'Keep what I said'
    assert self_dictation.cleanup_dictation_text('  ' + raw + '  ') == (raw, False, note)
    cloud.reset_mock()

    async def run():
        callback = runtime.callback
        callback.loop = asyncio.get_running_loop()
        callback.start_dictation()
        emit(runtime, raw, final=False)
        assert callback.stop_dictation()['dictation_status'] == 'thinking'
        await eventually(lambda: callback.dictation_status == 'idle')
        draft = runtime.state.pending_self_draft
        assert draft.text == raw
        assert draft.manual and not draft.previous
        assert chatbox(runtime) == []
        assert cloud.call_count == int(fault is not None)

    asyncio.run(run())


def test_local_cleanup_uses_chat_and_preserves_language_prompt(monkeypatch):
    monkeypatch.setattr(config, 'TRANSLATION_API_TYPE', 'local_llm')
    cloud = Mock()
    monkeypatch.setattr(self_dictation, 'dictation_chat_request', cloud)
    chat = Mock(return_value='  「后天晚上。」  ')
    translator = SimpleNamespace(api=SimpleNamespace(chat_complete=chat))
    result = self_dictation.cleanup_dictation_text('嗯明天中午不对后天晚上', translator=translator,
                                                   hot_words=['甘兰'])
    assert result == ('后天晚上。', True, 'applied')
    chat.assert_called_once()
    system, user = chat.call_args.args
    assert 'Never translate' in system
    assert json.loads(user) == {'transcript': '嗯明天中午不对后天晚上', 'hot_words': ['甘兰']}
    cloud.assert_not_called()
    assert self_dictation.cleanup_dictation_text('   ', translator=translator) == ('', False, 'empty')


def test_dictation_routes_temporarily_resume_muted_recognizer(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SYNC_VRC_MIC_STATE', True)
    state, callback = runtime.state, runtime.callback
    client = web.app.test_client()
    start, stop, toggle = [f'/api/self-dictation/{action}' for action in ('start', 'stop', 'toggle')]
    assert client.post(start, json={}).status_code == 409
    assert client.post(start, json={}).json['message'] == 'i18n:dictation.selfNotRunning'
    assert client.post(start, json={}, headers={'Origin': 'https://example.com'}).status_code == 403

    run_cleanup = Mock(return_value=('Final.', True, 'applied'))
    monkeypatch.setattr(self_dictation, 'cleanup_dictation_text', run_cleanup)
    state.mode_status['self'] = 'running'
    state.vrchat_mic_open = False
    state.recognition_started = True
    recognizer = state.recognition_instance = Mock()
    recognizer.flush_pending.side_effect = lambda: emit(runtime, 'Final words')

    async def post(path):
        response = await asyncio.to_thread(client.post, path, json={})
        assert response.status_code == 200
        assert response.json['success'] and response.json['self_action_at'] > 0
        assert response.json['dictation_status'] == response.json['self']['dictation_status']
        return response.json

    async def run():
        callback.loop = state.main_loop = asyncio.get_running_loop()
        assert (await post(start))['dictation_status'] == 'listening'
        assert state.recognition_active and callback._dictation_forced_resume
        await main._apply_mic_gate(state, True)
        recognizer.pause.assert_not_called()
        emit(runtime, 'Fin', final=False)
        assert (await post(start))['self']['dictation_preview'] == 'Fin'
        assert (await post(stop))['dictation_status'] in ('thinking', 'idle')
        await eventually(lambda: callback.dictation_status == 'idle')
        assert not state.recognition_active and not callback._dictation_forced_resume
        recognizer.resume.assert_called_once()
        recognizer.pause.assert_called_once()
        recognizer.flush_pending.assert_called_once()
        assert callback.pending_payload()['pending'] == 'Final.'
        assert run_cleanup.call_args.args == ('Final words',)
        assert (await post(stop))['dictation_status'] == 'idle'
        assert (await post(toggle))['dictation_status'] == 'listening'
        recognizer.flush_pending.side_effect = None
        assert (await post(toggle))['dictation_status'] in ('thinking', 'idle')
        await eventually(lambda: callback.dictation_status == 'idle')
        assert callback.pending_payload()['pending'] == 'Final.'
        run_cleanup.assert_called_once()
        assert chatbox(runtime) == []

    asyncio.run(run())


def test_stale_cleanup_cannot_publish_after_self_mode_closes(runtime, monkeypatch):
    callback = runtime.callback
    release, called = Event(), Event()

    def cleanup(*args, **kwargs):
        called.set()
        release.wait(3)
        return 'Late result', True, 'applied'

    monkeypatch.setattr(self_dictation, 'cleanup_dictation_text', cleanup)

    async def run():
        callback.loop = asyncio.get_running_loop()
        finished = asyncio.Event()

        async def restore():
            finished.set()

        callback.start_dictation()
        emit(runtime, 'Raw text')
        callback.stop_dictation(restore=restore)
        assert await asyncio.to_thread(called.wait, 2)
        callback.close_outputs()
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert callback.pending_payload()['dictation_status'] == 'idle'
        assert runtime.state.pending_self_draft is None
        assert chatbox(runtime) == []

    asyncio.run(run())


def test_local_flush_delivers_queued_finals_in_order(monkeypatch):
    receiver = Mock()
    monkeypatch.setattr(LocalSpeechRecognizer, '_create_vad', lambda self: None)
    recognizer = LocalSpeechRecognizer(receiver)
    entered, release = Event(), Event()

    def transcribe(audio, **kwargs):
        entered.set()
        release.wait(3)
        return str(audio[0]), {}

    monkeypatch.setattr(recognizer, '_transcribe', transcribe)
    try:
        recognizer._enqueue_transcribe(np.array([1]), is_final=True)
        assert entered.wait(2)
        recognizer._enqueue_transcribe(np.array([2]), is_final=True)
        recognizer._enqueue_transcribe(np.array([3]), is_final=True)
        release.set()
        recognizer.flush_pending()
        assert [call.args[0].text for call in receiver.on_result.call_args_list] == ['1', '2', '3']
    finally:
        release.set()
        recognizer._asr_executor.shutdown(wait=True)


def test_overlay_dictation_button_and_preview():
    payload = {'modes': {'self': 'running'}, 'self_confirm_supported': True, 'self': {
        'dictation_status': 'listening', 'dictation_preview': 'Live speech',
    }}
    listening = render.unified_view(payload, 'en', 1, 0, 0)
    assert listening['buttons']['dictation'] == ('Stop dictation', ('dictation_toggle',), True)
    assert listening['own'][0][1][0][0] == 'Live speech'
    payload['self']['dictation_status'] = 'thinking'
    thinking = render.unified_view(payload, 'en', 1, 0, 0)
    assert thinking['buttons']['dictation'] == ('Cleaning up…', None, False)
