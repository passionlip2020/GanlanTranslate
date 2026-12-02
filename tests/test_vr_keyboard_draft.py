"""Keyboard draft edits, confirmation, and MainLink synchronization."""

import asyncio
import time
from threading import Event, Thread
from unittest.mock import AsyncMock, Mock

import pytest

import app_state
import config
import main
import self_confirm
from osc_manager import osc_manager
from streaming_translation import ContextAwareTranslator
from ui import app as web
from vr_overlay.link import MainLink
from test_self_correction import FakeAPI, chatbox, emit, eventually, runtime


EDIT = '/api/self-confirm/edit'
CONFIRM = '/api/self-confirm/confirm'
UNDO = '/api/self-correction/undo'


@pytest.fixture(autouse=True)
def reset_keyboard_draft(monkeypatch):
    self_confirm.standalone.reset()
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', False)
    monkeypatch.setattr(web, '_self_action_at', 0)
    yield
    self_confirm.standalone.reset()


@pytest.fixture
def client():
    return web.app.test_client()


def version(fields):
    return {'pending_id': fields['pending_id'], 'revision': fields['pending_revision']}


def edit(client, op, **fields):
    response = client.post(EDIT, json={'op': op, **fields})
    assert response.status_code == 200
    assert response.json['success'] is True
    return response.json['self']


def undo(client, fields):
    response = client.post(UNDO, json={'target': 'pending', **version(fields)})
    assert response.status_code == 200
    return response.json['self']


def test_edit_security(client):
    body = {'op': 'append', 'text': 'hello'}
    assert client.post(EDIT, json=body, environ_overrides={'REMOTE_ADDR': '192.0.2.2'}).status_code == 403
    assert client.post(EDIT, json=body, headers={'Origin': 'http://example.com'}).status_code == 403
    assert client.post(EDIT, data='op=clear').status_code == 415
    assert client.post(EDIT, json=body, headers={'Origin': 'http://localhost'}).status_code == 200


@pytest.mark.parametrize('body', [
    [], {}, {'op': ['append']}, {'op': 'invalid'},
    {'op': 'append'}, {'op': 'append', 'text': ''}, {'op': 'append', 'text': 42},
    {'op': 'append', 'text': 'x' * 4001}, {'op': 'append', 'text': '\ud800'},
    {'op': 'replace', 'text': None}, {'op': 'replace', 'text': 'x' * 4001},
    {'op': 'replace', 'text': '\ud800'},
    {'op': 'backspace', 'count': True}, {'op': 'backspace', 'count': 0},
    {'op': 'backspace', 'count': 201}, {'op': 'backspace', 'count': 1.0},
    {'op': 'clear', 'pending_id': 'a' * 32},
    {'op': 'clear', 'revision': 1},
    {'op': 'clear', 'pending_id': 'a' * 32, 'revision': True},
    {'op': 'clear', 'pending_id': 'bad', 'revision': 1},
])
def test_edit_validates_body(client, body):
    response = client.post(EDIT, json=body)
    assert response.status_code == 400
    assert response.json['message'] == 'invalid_request'


def test_versioned_edits_and_undo(runtime, client):
    first = edit(client, 'append', text='A')
    second = edit(client, 'append', text='猫🙂', **version(first))
    assert second['pending'] == 'A猫🙂'
    assert second['pending_id'] == first['pending_id']
    assert second['pending_revision'] == first['pending_revision'] + 1

    stale = client.post(EDIT, json={'op': 'clear', **version(first)})
    assert stale.status_code == 409
    assert stale.json['message'] == 'stale'

    third = edit(client, 'backspace')
    assert third['pending'] == 'A猫'
    assert third['pending_correction']['can_undo']
    undone = undo(client, third)
    assert undone['pending'] == 'A猫🙂'
    assert undone['pending_correction']['diff']
    replaced = edit(client, 'replace', text='나', **version(undone))
    assert replaced['pending'] == '나'
    assert replaced['pending_correction']['diff'] == []

    emptied = edit(client, 'backspace', count=5, **version(replaced))
    assert emptied == {
        'pending': '', 'pending_id': None, 'pending_revision': 0,
        'pending_manual': False, 'pending_correction': {}, 'confirm_status': 'idle',
    }
    assert client.post(EDIT, json={'op': 'backspace'}).status_code == 409
    new = edit(client, 'replace', text='new')
    assert new['pending_id'] != first['pending_id']
    assert edit(client, 'replace', text='') == emptied
    edit(client, 'append', text='clear me')
    assert edit(client, 'clear') == emptied


def test_manual_draft_confirms_with_voice_toggle_off(runtime, client, monkeypatch):
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)

    async def run():
        runtime.callback.loop = asyncio.get_running_loop()
        draft = edit(client, 'append', text='Hello!')
        panel = client.get('/api/subtitles').json
        assert panel['self_confirm_mode'] is False
        assert panel['self']['pending_manual'] is True
        assert chatbox(runtime) == []
        assert client.post(CONFIRM, json=version(draft)).status_code == 202
        assert client.post(EDIT, json={'op': 'append', 'text': 'x'}).status_code == 409
        assert client.post(EDIT, json={'op': 'append', 'text': 'x', **version(draft)}).status_code == 409
        await eventually(lambda: chatbox(runtime) == ['Hello!'])
        assert runtime.callback.pending_payload()['confirm_status'] == 'sent'

    asyncio.run(run())


def test_voice_keyboard_undo_then_confirm(runtime, client, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', True)
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)

    async def run():
        runtime.callback.loop = asyncio.get_running_loop()
        emit(runtime, 'Meet in room B.')
        voice = runtime.callback.pending_payload()
        assert voice['pending_manual'] is False
        shortened = edit(client, 'backspace', count=2, **version(voice))
        appended = edit(client, 'append', text='A!', **version(shortened))
        assert appended['pending'] == 'Meet in room A!'
        undone = undo(client, appended)
        assert undone['pending'] == 'Meet in room '
        final = edit(client, 'append', text='C!', **version(undone))
        assert final['pending_id'] == voice['pending_id']
        assert client.post(CONFIRM, json=version(final)).status_code == 202
        await eventually(lambda: chatbox(runtime) == ['Meet in room C!'])

    asyncio.run(run())


@pytest.mark.parametrize('failure', ['translation_failed', 'send_failed'])
def test_standalone_retry_translates_and_sends(runtime, client, monkeypatch, failure):
    runtime.state.recognition_callback = None
    detector = Mock(return_value=runtime.state.language_detector)
    monkeypatch.setattr(main, '_create_language_detector', detector)
    api = runtime.state.translation_api
    if failure == 'translation_failed':
        api.output = lambda text: '[ERROR] test failure'
    send = AsyncMock(side_effect=OSError('test failure') if failure == 'send_failed' else None)
    monkeypatch.setattr(osc_manager, 'send_text', send)
    monkeypatch.setattr(config, 'SHOW_ORIGINAL_AND_LANG_TAG', False)
    update = Mock(wraps=main.update_subtitles)
    monkeypatch.setattr(main, 'update_subtitles', update)
    monkeypatch.setattr(main, 'subtitles_state', main.subtitles_state.copy())

    async def run():
        if failure == 'send_failed':
            runtime.state.main_loop = asyncio.get_running_loop()
        draft = edit(client, 'append', text='你好')
        extended = edit(client, 'append', text='！')
        draft = undo(client, extended)
        assert client.get('/api/subtitles').json['self']['pending'] == '你好'
        assert web._vr_payload()['self']['pending_manual'] is True
        assert client.post(CONFIRM, json=version(draft)).status_code == 202
        await eventually(lambda: self_confirm.standalone.pending_payload()['confirm_status'] == failure)
        update.assert_not_called()
        if failure == 'translation_failed':
            send.assert_not_awaited()
        retry = self_confirm.standalone.pending_payload()
        assert retry['pending'] == '你好'
        assert retry['pending_id'] == draft['pending_id']
        assert retry['pending_revision'] == draft['pending_revision'] + 1
        assert client.post(CONFIRM, json=version(draft)).status_code == 409

        api.output = lambda text: f'primary/{text}'
        send.reset_mock(side_effect=True)
        assert client.post(CONFIRM, json=version(retry)).status_code == 202
        await eventually(lambda: self_confirm.standalone.pending_payload()['confirm_status'] == 'sent')
        assert send.await_args.args == ('primary/你好',)
        assert send.await_args.kwargs['ongoing'] is False
        update.assert_called_once_with('你好', 'primary/你好', False)
        assert client.get('/api/subtitles').json['translated'] == 'primary/你好'
        detector.assert_called_once_with()

    asyncio.run(run())


def test_standalone_when_entire_service_is_stopped(client, monkeypatch):
    monkeypatch.setattr(app_state, 'get_state', lambda: None)
    monkeypatch.setattr(main, 'subtitles_state', main.subtitles_state.copy())
    monkeypatch.setattr(main, '_create_language_detector', lambda: Mock(detect=lambda text: {'language': 'ja'}))
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', True)
    monkeypatch.setattr(config, 'TARGET_LANGUAGE', 'en')
    monkeypatch.setattr(config, 'SHOW_ORIGINAL_AND_LANG_TAG', False)
    monkeypatch.setattr(config, 'ENABLE_JA_FURIGANA', False)
    monkeypatch.setattr(config, 'TEXT_FANCY_STYLE', 'none')
    api = FakeAPI('translated')
    build = Mock(side_effect=lambda state, cfg: setattr(state, 'translator', ContextAwareTranslator(api)))
    monkeypatch.setattr('streaming_translation.reinitialize_translator', build)
    send = AsyncMock()
    monkeypatch.setattr(osc_manager, 'send_text', send)

    async def run():
        draft = edit(client, 'replace', text='こんにちは')
        assert client.post(CONFIRM, json=version(draft)).status_code == 202
        await eventually(lambda: self_confirm.standalone.pending_payload()['confirm_status'] == 'sent')
        build.assert_called_once()
        assert send.await_args.args == ('translated/こんにちは',)
        assert client.get('/api/subtitles').json['original'] == 'こんにちは'

    asyncio.run(run())


def test_switch_to_active_callback_discards_standalone_draft(runtime, client):
    runtime.state.recognition_callback = None
    stopped = edit(client, 'append', text='stopped')
    runtime.state.recognition_callback = runtime.callback
    assert client.get('/api/subtitles').json['self']['pending'] == ''
    runtime.state.recognition_callback = None
    assert client.post(CONFIRM, json=version(stopped)).status_code == 409


@pytest.mark.parametrize('undo_first', [False, True])
def test_mainlink_fifo_and_immediate_echo(monkeypatch, undo_first):
    link = MainLink(udp_port=0)
    link.hello_ok_at = time.time()
    link.payload = {'self': {'original': 'last subtitle'}}
    seen = []
    finished = Event()

    def request(path, body, **kwargs):
        seen.append((path, body, link.snapshot().get('self', {}), link.version))
        index = len(seen)
        if index == 2:
            link._receive_payload({'self_action_at': 0, 'self': {'original': 'new subtitle', 'pending': ''}})
            assert link.snapshot()['self']['pending'] == 'A'
        values = {
            1: ('A', 1),
            2: ('AB', 2),
            3: ('A', 3),
        }
        if path != CONFIRM:
            text, revision = values[index]
            return True, {'self_action_at': index, 'self': {
                'pending': text, 'pending_id': 'a' * 32, 'pending_revision': revision,
            }}
        finished.set()
        return True, {}

    monkeypatch.setattr(link, 'request', request)
    link.self_confirm_edit('append', text='A')
    link.self_confirm_edit('append', text='B')
    if undo_first:
        link.self_confirm_keyboard_action('undo')
    link.self_confirm_send_latest()
    worker = Thread(target=link._self_action_loop, daemon=True)
    worker.start()
    try:
        assert finished.wait(3)
        assert [path for path, *_ in seen] == ([EDIT, EDIT, UNDO, CONFIRM] if undo_first else [EDIT, EDIT, CONFIRM])
        assert seen[0][1] == {'op': 'append', 'text': 'A'}
        assert seen[1][1] == {'op': 'append', 'text': 'B'}
        assert seen[1][2]['pending'] == 'A'
        if undo_first:
            assert seen[2][1] == {'pending_id': 'a' * 32, 'revision': 2, 'target': 'pending'}
        _, confirm_body, preview, _ = seen[-1]
        assert confirm_body == {'pending_id': 'a' * 32, 'revision': 3 if undo_first else 2}
        assert preview['pending'] == ('A' if undo_first else 'AB')
        assert preview['original'] == 'new subtitle'
        assert all(current[3] > previous[3] for previous, current in zip(seen, seen[1:]))
    finally:
        link.stop()
        worker.join(2)
