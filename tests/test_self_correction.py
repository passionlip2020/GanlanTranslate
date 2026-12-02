"""Regression coverage for spoken edits, local glossary fixes and their output path."""

import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import config
import main
import plugin_manager
import recognition_handler as recognition
import self_correction as correction
import word_settings
from app_state import AppState, get_state, set_state
from ipc_client import IPCClient
from presets import DEFAULT_PRESET_FIELDS
from shared.vrchat_bridge import deserialize_message
from speech_recognizers.base_speech_recognizer import RecognitionEvent
from streaming_translation import pipeline
from streaming_translation.api.openrouter import OpenRouterAPI
from streaming_translation.core.context_aware import ContextAwareTranslator
from ui import app as web


@pytest.mark.parametrize('text', [
    '修正识别，把苹果改成梨', '修正識別，把苹果換成梨', '嗯，修整识别把苹果改成梨',
    '修正是别，把苹果改成梨', '識別修正，把苹果改成梨', '纠错删掉苹果',
])
def test_triggers(text):
    assert correction.match_trigger(text, '我吃苹果。').instruction


@pytest.mark.parametrize('text', [
    '修正后的方案我们再讨论', '修正是必要的', '识别修正很重要', '修改识别参数',
    '纠正识别错误的方法是换成另一个模型', '我们说了修正识别', '修正指令的样式改成蓝色',
])
def test_aliases_with_current_sentence_do_not_consume_chat(text):
    assert correction.match_trigger(text, '我吃苹果。') is None


@pytest.mark.parametrize(('old', 'instruction', 'expected'), [
    ('我去南京，  然后回家。', '把南京改成杭州', '我去杭州，  然后回家。'),
    ('我認識周宇桐。', '不是周宇桐，是周雨桐', '我認識周雨桐。'),
    ('我認識周宇桐。', '是周雨桐，不是周宇桐', '我認識周雨桐。'),
    ('我做的事很好。', '不是我做的事，是他做的事', '他做的事很好。'),
    ('我認識周宇桐。', '將周宇桐換成周雨桐', '我認識周雨桐。'),
    ('去南京再回来。', '把南京删掉', '去再回来。'),
    ('我吃苹果。', '在苹果后面加上和梨', '我吃苹果和梨。'),
    ('我吃苹果。', '在苹果前面插入红色的', '我吃红色的苹果。'),
    ('先吃苹果再喝汤。', '先把苹果改成梨，然後刪掉再喝汤', '先吃梨。'),
    ('我认识沈书宁。', '沈书宁的宁，金字旁右边是命令的令', '我认识沈书铃。'),
    ('我认识岳民民。', '岳民民的两个民，左边是日，右边是月亮的月', '我认识岳明明。'),
    ('我認識周宇桐。', '周宇桐的宇是下雨的雨', '我認識周雨桐。'),
    ('周、宇桐到了。', '把周宇桐改成周雨桐', '周、雨桐到了。'),
    ('周宇桐到了。', '把周雨桐改成周語桐', '周語桐到了。'),
    ('We use Kubernets,  daily.', 'Kubernets 拼寫是 K U B E R N E T E S', 'We use Kubernetes,  daily.'),
    ('It runs on Kubernets.', 'K. U. B. E. R. N. E. T. E. S.', 'It runs on Kubernetes.'),
    ('We use tea.', '在 tea 前面加上 black', 'We use black tea.'),
    ('We use tea.', '把 tea 改成「coffee,  too」', 'We use coffee,  too.'),
    ('原来的文本。', '整句改成 I like tea,  too.', 'I like tea,  too.'),
    ('原来的文本。', 'I like tea,  too.', 'I like tea,  too.'),
])
def test_rules(old, instruction, expected):
    result = correction.resolve_rules(old, instruction)
    assert result.status == 'applied', result
    assert result.text == expected


@pytest.mark.parametrize(('old', 'instruction', 'reason'), [
    ('我吃苹果。', '把地球改成梨', 'target'),
    ('我吃苹果也带了苹果。', '把苹果改成梨', 'target'),
    ('我找周宇桐和周语桐。', '把周雨桐改成李四', 'target'),
    ('我吃苹果。', '把苹果改成梨，然后删掉桃子', 'target'),
    ('我吃苹果。', '把苹果改成苹果', 'no_change'),
    ('苹果。', '删除苹果', 'no_change'),
    ('岳民民来了。', '岳民民的民，左边是日，右边是月亮的月', 'target'),
])
def test_rules_refuse_to_guess_or_apply_a_subset(old, instruction, reason):
    assert correction.resolve_rules(old, instruction) == correction.Resolution('failed', message=reason)


@pytest.mark.parametrize(('final', 'draft', 'terms', 'expected'), [
    ('我见周宇桐。', '', ['周雨桐'], '我见周雨桐。'),
    ('我见岳民民。', '', ['岳明明'], '我见岳明明。'),
    ('我见沈舒宁。', '我见沈书铃。', ['沈书铃'], '我见沈书铃。'),
    ('我见周宇桐。', '我见周雨桐。', ['周雨桐', '周语桐'], '我见周宇桐。'),
    ('岳民民和岳民民到了。', '', ['岳明明'], '岳民民和岳民民到了。'),
    ('岳民民和岳民民到了。', '岳民民和岳明明到了。', ['岳明明'], '岳民民和岳明明到了。'),
    ('今天喝茶。', '我见周雨桐。', ['周雨桐', '查'], '今天喝茶。'),
    ('书宁到了。', '', ['书铃', '宁到'], '书宁到了。'),
    ('我见沈舒宁。', '', [], '我见沈舒宁。'),
])
def test_glossary_uniqueness_and_draft(final, draft, terms, expected):
    result, fixes = correction.glossary_fix(final, draft=draft, terms=terms)
    assert result == expected
    assert bool(fixes) == (result != final)


class FakeAPI:
    SUPPORTS_CONTEXT = True

    def __init__(self, label):
        self.label = label
        self.calls = []
        self.output = lambda text: f'{self.label}/{text}'

    def translate(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self.output(text)


@pytest.fixture
def runtime(monkeypatch):
    for key, value in {
        'SELF_CORRECTION_MODE': 'rules',
        'SELF_ASR_GLOSSARY_FIX_ENABLED': False,
        'ENABLE_TRANSLATION': True,
        'ENABLE_REVERSE_TRANSLATION': False,
        'TARGET_LANGUAGE': 'en',
        'SECONDARY_TARGET_LANGUAGE': None,
        'SOURCE_LANGUAGE': 'auto',
        'SMART_TARGET_PRIMARY_ENABLED': False,
        'SMART_TARGET_SECONDARY_ENABLED': False,
        'SHOW_PARTIAL_RESULTS': False,
        'TRANSLATE_PARTIAL_RESULTS': False,
        'ENABLE_JA_FURIGANA': False,
        'ENABLE_ZH_PINYIN': False,
        'TEXT_FANCY_STYLE': 'none',
        'REMOVE_TRAILING_PERIOD': False,
    }.items():
        monkeypatch.setattr(config, key, value)
    state = AppState()
    state.language_detector = SimpleNamespace(detect=lambda text: {'language': 'zh-CN'})
    state.current_asr_backend = 'local'
    state.translation_api = FakeAPI('primary')
    state.secondary_translation_api = FakeAPI('second')
    state.backwards_translation_api = FakeAPI('back')
    state.translator = ContextAwareTranslator(state.translation_api)
    state.secondary_translator = ContextAwareTranslator(state.secondary_translation_api)
    state.backwards_translator = ContextAwareTranslator(state.backwards_translation_api, context_aware=False)
    callback = state.recognition_callback = recognition.VRChatRecognitionCallback(state)
    monkeypatch.setattr(recognition, 'ensure_secondary_translator', lambda *args: True)
    monkeypatch.setattr(plugin_manager, 'filter_partial_source', Mock(side_effect=lambda text: text))
    monkeypatch.setattr(plugin_manager, 'filter_source', Mock(side_effect=lambda text: text))
    monkeypatch.setattr(plugin_manager, 'filter_chatbox', lambda text, ongoing: text)
    monkeypatch.setattr(plugin_manager, 'emit', Mock())
    monkeypatch.setattr(recognition.osc_manager, '_ipc_client', None)
    udp = MagicMock()
    monkeypatch.setattr(recognition.osc_manager, 'get_udp_client', lambda: udp)
    former = get_state()
    set_state(state)
    try:
        yield SimpleNamespace(state=state, callback=callback, udp=udp)
    finally:
        callback.close_outputs()
        state.executor.shutdown(wait=True)
        state.audio_executor.shutdown(wait=True)
        state.asr_send_executor.shutdown(wait=True)
        set_state(former)


def emit(runtime, text, final=True):
    runtime.callback.on_result(RecognitionEvent(text=text, is_final=final))


async def eventually(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.002)
    await asyncio.wait_for(poll(), timeout=4)


def status(runtime):
    return runtime.state.subtitles_state.get('self_correction', {})


def chatbox(runtime):
    return [
        call.args[1][0] for call in runtime.udp.send_message.call_args_list
        if call.args[0] == '/chatbox/input'
    ]


async def initial(runtime, text='我吃苹果。'):
    runtime.callback.loop = asyncio.get_running_loop()
    emit(runtime, text)
    await eventually(lambda: runtime.state.subtitles_state['original'] == text)
    await asyncio.sleep(0)


@pytest.mark.parametrize('kind', ['off', 'custom_audio'])
def test_disabled_paths_have_zero_correction_and_glossary_calls(runtime, monkeypatch, kind):
    trigger = Mock(side_effect=AssertionError('correction parser invoked'))
    word_list = Mock(side_effect=AssertionError('hot words loaded'))
    monkeypatch.setattr(correction, 'match_trigger', trigger)
    monkeypatch.setattr(word_settings, 'get_hot_words', word_list)
    monkeypatch.setattr(runtime.state.translation_api, 'request_correction_json', Mock(), raising=False)
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    if kind == 'off':
        monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'off')
    else:
        runtime.state.current_asr_backend = kind
        monkeypatch.setattr(config, 'SELF_ASR_GLOSSARY_FIX_ENABLED', True)
    emit(runtime, '修正识别，把苹果改成梨')
    assert runtime.state.subtitles_state['original'] == '修正识别，把苹果改成梨'
    assert len(chatbox(runtime)) == 1
    trigger.assert_not_called()
    word_list.assert_not_called()
    runtime.state.translation_api.request_correction_json.assert_not_called()


def test_vad_continuation_hides_partials_and_spans_recognizer_sessions(runtime):
    async def run():
        await initial(runtime)
        emit(runtime, '修正识', final=False)
        assert not plugin_manager.filter_partial_source.called
        assert len(chatbox(runtime)) == 1
        emit(runtime, '修正识别')
        assert status(runtime)['status'] == 'waiting'
        assert runtime.callback._continuation.deadline - recognition.time.monotonic() == pytest.approx(15, abs=.1)
        runtime.callback.on_session_stopped()
        runtime.callback.on_session_started()
        emit(runtime, '把苹果')
        assert status(runtime)['status'] == 'waiting'
        emit(runtime, '改成', final=False)
        assert not plugin_manager.filter_partial_source.called
        emit(runtime, '改成梨')
        await eventually(lambda: status(runtime).get('revision') == 1)
        assert runtime.state.subtitles_state['original'] == '我吃梨。'
        assert plugin_manager.filter_source.call_count == 1
        assert len(chatbox(runtime)) == 2
    asyncio.run(run())


def test_continuation_timeout_clears_it_without_a_new_callback(runtime, monkeypatch):
    assert correction.CONTINUATION_SECONDS == 15
    monkeypatch.setattr(correction, 'CONTINUATION_SECONDS', .02)

    async def run():
        await initial(runtime)
        emit(runtime, '修正识别，把苹果改成')
        assert status(runtime)['status'] == 'waiting'
        await eventually(lambda: not status(runtime))
        emit(runtime, '今天喝茶。')
        await eventually(lambda: runtime.state.subtitles_state['original'] == '今天喝茶。')
        assert not status(runtime)
    asyncio.run(run())


def test_no_current_sentence_consumes_exact_command(runtime):
    emit(runtime, '修正识别，把苹果改成梨')
    assert status(runtime)['message'] == 'no_current'
    assert chatbox(runtime) == []
    plugin_manager.filter_source.assert_not_called()


def test_glossary_runs_before_plugins_and_after_voice_routing(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_ASR_GLOSSARY_FIX_ENABLED', True)
    hot_words = Mock(return_value={'languages': {
        'zh-cn': {'custom': ['岳明明'], 'builtin': ['周雨桐']},
        'en': {'custom': ['Wendy']},
    }})
    monkeypatch.setattr(word_settings, 'get_hot_words', hot_words)
    plugin_manager.filter_source.side_effect = lambda text: '他说：' + text

    async def run():
        runtime.callback.loop = asyncio.get_running_loop()
        emit(runtime, '我见岳明明。', final=False)
        emit(runtime, '我见岳民民和周宇桐。')
        await eventually(lambda: status(runtime).get('message') == 'glossary')
        plugin_manager.filter_source.assert_called_once_with('我见岳明明和周宇桐。')
        assert runtime.state.translation_api.calls[0][0] == '他说：我见岳明明和周宇桐。'
        assert status(runtime)['glossary_applied'] == [{'from': '岳民民', 'to': '岳明明'}]
        emit(runtime, '修正识别，把岳明明改成小岳')
        await eventually(lambda: status(runtime).get('revision') == 1)
        assert runtime.state.subtitles_state['original'] == '他说：我见小岳和周宇桐。'
        assert hot_words.call_count == 1
        assert plugin_manager.filter_source.call_count == 1
    asyncio.run(run())


def test_empty_custom_glossary_skips_matching(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_ASR_GLOSSARY_FIX_ENABLED', True)
    monkeypatch.setattr(word_settings, 'get_hot_words', lambda: {'languages': {'zh-cn': {'custom': []}}})
    matcher = Mock()
    monkeypatch.setattr(correction, 'glossary_fix', matcher)
    asyncio.run(initial(runtime))
    matcher.assert_not_called()


def llm_answer(action='replace', target='苹果', replacement='梨'):
    return {'action': action, 'target': target, 'replacement': replacement, 'reason': 'requested'}


def test_rule_hit_never_calls_llm_even_in_llm_mode(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'rules_llm')
    request = Mock(side_effect=AssertionError('LLM invoked for a rule'))
    runtime.state.translation_api.request_correction_json = request

    async def run():
        await initial(runtime)
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(lambda: status(runtime).get('revision') == 1)
        emit(runtime, '修正识别，把不存在的词改成香蕉')
        assert status(runtime)['message'] == 'target'
        request.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize(('answer', 'message'), [
    (llm_answer(), 'applied'),
    (llm_answer(action='unclear', target='', replacement=''), 'unclear'),
    ('bad JSON', 'invalid_response'),
    (llm_answer(target='我'), 'invalid_response'),
    (llm_answer(replacement='桃'), 'invalid_response'),
    (llm_answer(target='苹果', replacement='苹果'), 'no_change'),
    (llm_answer(action='replace_all'), 'invalid_response'),
    (llm_answer(target='橘子'), 'invalid_response'),
])
def test_llm_fallback_is_single_and_locally_validated(runtime, monkeypatch, answer, message):
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'rules_llm')
    request = Mock(return_value=answer)
    runtime.state.translation_api.request_correction_json = request

    async def run():
        await initial(runtime)
        emit(runtime, '修正识别，苹果这处需要更正为梨')
        await eventually(lambda: status(runtime).get('message') == message)
        request.assert_called_once_with('我吃苹果。', '苹果这处需要更正为梨')
        assert len(chatbox(runtime)) == (2 if message == 'applied' else 1)
        assert runtime.state.subtitles_state['original'] == ('我吃梨。' if message == 'applied' else '我吃苹果。')
    asyncio.run(run())


@pytest.mark.parametrize('mode', ['rules', 'rules_llm'])
def test_unmatched_without_usable_llm_is_safe(runtime, monkeypatch, mode):
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', mode)

    async def run():
        await initial(runtime)
        emit(runtime, '修正识别，苹果这处需要更正为梨')
        await eventually(lambda: status(runtime).get('status') == 'failed')
        assert status(runtime)['message'] == 'unclear'
        assert len(chatbox(runtime)) == 1
    asyncio.run(run())


def test_english_source_spells_under_the_chinese_voice_command(runtime, monkeypatch):
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    runtime.state.language_detector = SimpleNamespace(detect=lambda text: {'language': 'en'})

    async def run():
        await initial(runtime, 'We use Kubernets,  daily.')
        emit(runtime, '修正識別，把 Kubernets 改成 K U B E R N E T E S')
        await eventually(lambda: status(runtime).get('revision') == 1)
        assert runtime.state.subtitles_state['original'] == 'We use Kubernetes,  daily.'
        assert runtime.state.subtitles_state['translated'] == ''
    asyncio.run(run())


def test_speech_only_can_use_configured_openrouter_without_a_translator(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'rules_llm')
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    monkeypatch.setattr(config, 'TRANSLATION_API_TYPE', 'openrouter')
    monkeypatch.setattr(config, 'LLM_API_KEY', 'test-placeholder')
    monkeypatch.setattr(config, 'LLM_BASE_URL', 'https://example.test/v1')
    monkeypatch.setattr(config, 'LLM_MODEL', 'test-model')
    runtime.state.translation_api = runtime.state.translator = None
    request = Mock(return_value=llm_answer())
    create_api = Mock(return_value=SimpleNamespace(client=MagicMock(), request_correction_json=request))
    monkeypatch.setattr(pipeline, '_build_api', create_api)

    async def run():
        await initial(runtime)
        create_api.assert_not_called()
        emit(runtime, '修正识别，苹果这处需要更正为梨')
        await eventually(lambda: status(runtime).get('revision') == 1)
        request.assert_called_once_with('我吃苹果。', '苹果这处需要更正为梨')
        assert runtime.state.subtitles_state['original'] == '我吃梨。'
        assert create_api.call_args.args[0] is OpenRouterAPI
    asyncio.run(run())


def test_llm_wall_clock_timeout_keeps_prior_result(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'rules_llm')
    release = Event()

    def slow_request(*args):
        release.wait(5)
        return llm_answer()

    request = Mock(side_effect=slow_request)
    runtime.state.translation_api.request_correction_json = request

    async def run():
        await initial(runtime)
        start = asyncio.get_running_loop().time()
        emit(runtime, '修正识别，苹果这处需要更正为梨')
        await eventually(lambda: status(runtime).get('message') == 'timeout')
        assert 1.9 < asyncio.get_running_loop().time() - start < 3.0
        request.assert_called_once()
        assert runtime.state.subtitles_state['original'] == '我吃苹果。'
        assert len(chatbox(runtime)) == 1

    try:
        asyncio.run(run())
    finally:
        release.set()


@pytest.mark.parametrize('json_text', ['{"action":"unclear"}', 'oops', '{"a":"1","a":"2"}'])
def test_openrouter_uses_dedicated_nonstreaming_json_request(json_text):
    api = object.__new__(OpenRouterAPI)
    api._client_mgr = SimpleNamespace(client=MagicMock())
    api.model = 'mock-model'
    api._default_headers = {}
    api._call_api = Mock(side_effect=AssertionError('ordinary translation path invoked'))
    sdk = api.client.with_options.return_value
    sdk.chat.completions.create.return_value = SimpleNamespace(choices=[
        SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json_text)),
    ])
    if 'unclear' in json_text:
        assert api.request_correction_json('我吃苹果。', '说错了') == {'action': 'unclear'}
    else:
        with pytest.raises(ValueError):
            api.request_correction_json('我吃苹果。', '说错了')
    api.client.with_options.assert_called_once_with(timeout=2.0, max_retries=0)
    sdk.chat.completions.create.assert_called_once()
    options = sdk.chat.completions.create.call_args.kwargs
    assert options['stream'] is False
    assert options['response_format'] == {'type': 'json_object'}
    api._call_api.assert_not_called()


@pytest.mark.parametrize(('failed_backend', 'reason'), [
    ('translation_api', 'primary_failed'), ('secondary_translation_api', 'secondary_failed'),
    ('backwards_translation_api', 'reverse_failed'),
])
def test_any_required_translation_failure_preserves_all_previous_outputs(runtime, monkeypatch, failed_backend, reason):
    monkeypatch.setattr(config, 'SECONDARY_TARGET_LANGUAGE', 'ja')
    monkeypatch.setattr(config, 'ENABLE_REVERSE_TRANSLATION', True)

    async def run():
        await initial(runtime)
        old = runtime.state.subtitles_state.copy()
        before = (runtime.state.translator.get_contexts(), runtime.state.secondary_translator.get_contexts())
        getattr(runtime.state, failed_backend).output = lambda _: '[ERROR] test'
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(lambda: status(runtime).get('message') == reason)
        assert all(runtime.state.subtitles_state[key] == value for key, value in old.items())
        assert (runtime.state.translator.get_contexts(), runtime.state.secondary_translator.get_contexts()) == before
        assert len(chatbox(runtime)) == 1
        assert plugin_manager.emit.call_count == 1
    asyncio.run(run())


@pytest.mark.parametrize('invalidate', ['new_final', 'double_mute', 'stop', 'configuration'])
def test_late_revision_never_publishes_or_records(runtime, monkeypatch, invalidate):
    monkeypatch.setattr(config, 'SYNC_VRC_MIC_STATE', invalidate == 'double_mute')
    revision_started, release = Event(), Event()
    completed = None
    original_work = runtime.callback._apply_spoken_edit

    async def observe_task(*args):
        try:
            await original_work(*args)
        finally:
            completed.set()

    monkeypatch.setattr(runtime.callback, '_apply_spoken_edit', observe_task)
    monkeypatch.setattr(main.osc_manager, 'clear_chatbox', AsyncMock())
    monkeypatch.setattr(main, '_apply_mic_gate', AsyncMock())

    def translate(text):
        if text == '我吃梨。':
            revision_started.set()
            assert release.wait(5)
        return f'translated/{text}'

    runtime.state.translation_api.output = translate

    async def run():
        nonlocal completed
        completed = asyncio.Event()
        await initial(runtime)
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(revision_started.is_set)
        if invalidate == 'new_final':
            emit(runtime, '明天再见。')
            await eventually(lambda: runtime.state.subtitles_state['original'] == '明天再见。')
        elif invalidate == 'double_mute':
            await main.handle_mute_change(runtime.state, True)
            await main.handle_mute_change(runtime.state, True)
            main.osc_manager.clear_chatbox.assert_awaited_once()
        elif invalidate == 'stop':
            task = asyncio.create_task(asyncio.sleep(60))
            runtime.state.mode_tasks['self'] = task
            runtime.state.mode_status['self'] = 'running'
            await main.stop_modes(runtime.state, ['self'])
            emit(runtime, '迟到的识别终句。')
        else:
            config_post = await asyncio.to_thread(
                web.app.test_client().post, '/api/target-language', json={'target_language': 'de'},
            )
            assert config_post.status_code == 200
        previous = runtime.state.subtitles_state.copy()
        history = runtime.state.translator.get_contexts()
        sent = chatbox(runtime)
        release.set()
        await asyncio.wait_for(completed.wait(), timeout=3)
        assert runtime.state.subtitles_state == previous
        assert runtime.state.translator.get_contexts() == history
        assert chatbox(runtime) == sent
        assert all(entry['source'] != '我吃梨。' for entry in history)
        assert not status(runtime)

    try:
        asyncio.run(run())
    finally:
        release.set()


def test_dual_targets_reverse_history_context_and_api_undo(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SECONDARY_TARGET_LANGUAGE', 'ja')
    monkeypatch.setattr(config, 'ENABLE_REVERSE_TRANSLATION', True)
    client = web.app.test_client()

    async def run():
        await initial(runtime)
        old = runtime.state.subtitles_state.copy()
        uid = runtime.state.translator.get_contexts()[0]['utterance_id']
        for translator in (runtime.state.translator, runtime.state.secondary_translator):
            translator.add_external_speech('foreign context')
        runtime.callback.last_partial_translation = 'old draft'
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(lambda: status(runtime).get('revision') == 1)
        assert runtime.state.subtitles_state['reverse_translated'] == 'back/primary/我吃梨。'
        for translator in (runtime.state.translator, runtime.state.secondary_translator):
            history = translator.get_contexts()
            assert [item['source'] for item in history] == ['foreign context', '我吃梨。']
            assert history[1]['utterance_id'] == uid
            text, options = translator.translation_api.calls[-1]
            assert text == '我吃梨。'
            assert 'previous_translation' not in options
            assert options['source_language'] == 'zh-CN'
            assert options['context_pairs'] == [
                {'source': '[Others] foreign context', 'target': '', 'speaker': 'others'},
            ]
        subtitles = client.get('/api/subtitles').get_json()
        assert subtitles['self_correction']['utterance_id'] == uid
        assert subtitles['self_correction']['can_undo']
        assert subtitles['self_correction']['diff'] == [
            {'op': 'equal', 'text': '我吃'}, {'op': 'delete', 'text': '苹果'},
            {'op': 'insert', 'text': '梨'}, {'op': 'equal', 'text': '。'},
        ]
        vr = web._vr_payload()['self']
        assert vr['original'] == '我吃梨。'
        assert vr['translated'] == 'primary/我吃梨。\nsecond/我吃梨。'
        assert 'self_correction' not in vr
        assert len(chatbox(runtime)) == 2
        data = {'utterance_id': uid, 'revision': 1}
        url = '/api/self-correction/undo'
        assert client.post(url, json=data, headers={'Origin': 'http://external.test'}).status_code == 403
        assert client.post(url, json=data, environ_overrides={'REMOTE_ADDR': '10.0.0.1'}).status_code == 403
        assert client.post(url, json={**data, 'revision': True}).status_code == 400
        assert client.post(url, json={**data, 'utterance_id': 'a' * 32}, environ_overrides={'REMOTE_ADDR': '10.0.0.1'}).status_code == 403
        assert (await asyncio.to_thread(client.post, url, json={**data, 'revision': 5})).status_code == 409
        response = await asyncio.to_thread(client.post, url, json=data, headers={'Origin': 'http://localhost'})
        assert response.status_code == 200
        assert all(runtime.state.subtitles_state[key] == value for key, value in old.items())
        assert status(runtime)['revision'] == 2
        assert not status(runtime)['can_undo']
        assert len(chatbox(runtime)) == 3
        assert chatbox(runtime)[2] == chatbox(runtime)[0]
        for translator in (runtime.state.translator, runtime.state.secondary_translator):
            assert len(translator.translation_api.calls) == 2
            assert translator.get_contexts()[1]['source'] == '我吃苹果。'
            assert translator.get_contexts()[1]['utterance_id'] == uid
        assert (await asyncio.to_thread(client.post, url, json=data)).status_code == 409

    asyncio.run(run())


def test_speech_only_with_sequential_revisions_and_ipc_resends(runtime, monkeypatch):
    monkeypatch.setattr(config, 'ENABLE_TRANSLATION', False)
    manager = recognition.osc_manager
    ipc = IPCClient()
    ipc._mode = 'delegate'
    ipc._delegate_osc_enabled = True
    ipc._writer = SimpleNamespace(write=Mock(), drain=AsyncMock())
    monkeypatch.setattr(manager, '_ipc_client', ipc)

    async def run():
        await initial(runtime)
        emit(runtime, '修正识别，把苹果改成梨')
        await eventually(lambda: status(runtime).get('revision') == 1)
        emit(runtime, '修正识别，把梨改成桃')
        await eventually(lambda: status(runtime).get('revision') == 2)
        uid = status(runtime)['utterance_id']
        assert not await runtime.callback.undo_correction(uid, 1)
        assert await runtime.callback.undo_correction(uid, 2)
        assert await runtime.callback.undo_correction(uid, 3)
        assert status(runtime)['revision'] == 4
        assert runtime.state.subtitles_state['translated'] == ''
        assert runtime.state.translation_api.calls == []
        packets = [
            deserialize_message(call.args[0].decode()) for call in ipc._writer.write.call_args_list
        ]
        assert [packet['text'] for packet in packets] == ['我吃苹果。', '我吃梨。', '我吃桃。', '我吃梨。', '我吃苹果。']
        assert chatbox(runtime) == []

    asyncio.run(run())


def test_ipc_rechecks_revision_at_the_actual_write(runtime, monkeypatch):
    ipc = IPCClient()
    ipc._mode = 'delegate'
    ipc._delegate_osc_enabled = True
    ipc._writer = SimpleNamespace(write=Mock(), drain=AsyncMock())
    monkeypatch.setattr(recognition.osc_manager, '_ipc_client', ipc)

    async def run():
        await initial(runtime)
        async with ipc._lock:
            emit(runtime, '修正识别，把苹果改成梨')
            await eventually(lambda: status(runtime).get('revision') == 1)
            assert ipc._writer.write.call_count == 1
            runtime.callback.discard_pending_outputs()
        await asyncio.sleep(0)
        assert ipc._writer.write.call_count == 1
        assert not status(runtime)
    asyncio.run(run())


def test_enabled_correction_preserves_ordinary_finals_in_completion_order(runtime):
    first_started, release_first = Event(), Event()
    second_started, release_second = Event(), Event()

    def translate(text):
        if text == '第一句。':
            first_started.set()
            assert release_first.wait(5)
        else:
            second_started.set()
            assert release_second.wait(5)
        return 'translated/' + text

    runtime.state.translation_api.output = translate

    async def run():
        runtime.callback.loop = asyncio.get_running_loop()
        emit(runtime, '第一句。')
        await eventually(first_started.is_set)
        emit(runtime, '第二句。')
        await eventually(second_started.is_set)
        release_first.set()
        await eventually(lambda: runtime.state.subtitles_state['original'] == '第一句。')
        assert runtime.callback._editable is None
        release_second.set()
        await eventually(lambda: runtime.state.subtitles_state['original'] == '第二句。')
        assert runtime.callback._editable.snapshot.text == '第二句。'
        assert len(chatbox(runtime)) == 2
        assert [entry['source'] for entry in runtime.state.translator.get_contexts()] == [
            '第二句。', '第一句。',
        ]

    try:
        asyncio.run(run())
    finally:
        release_first.set()
        release_second.set()


def test_configuration_api_validates_and_applies_while_running(runtime, monkeypatch):
    client = web.app.test_client()
    original_config = web._snapshot_runtime_config()
    monkeypatch.setattr(web, '_get_service_lifecycle', lambda: 'running')
    service_loop = Mock()
    monkeypatch.setattr(web, 'service_loop', service_loop)
    assert {'SELF_CORRECTION_MODE', 'SELF_ASR_GLOSSARY_FIX_ENABLED'} <= set(DEFAULT_PRESET_FIELDS)
    try:
        current = client.get('/api/config').get_json()['translation']
        assert current['self_correction_mode'] == 'rules'
        assert current['self_asr_glossary_fix_enabled'] is False
        request = {'translation': {'self_correction_mode': 'rules_llm', 'self_asr_glossary_fix_enabled': True}}
        assert client.post('/api/config', json=request).status_code == 200
        assert config.SELF_CORRECTION_MODE == 'rules_llm'
        assert config.SELF_ASR_GLOSSARY_FIX_ENABLED is True
        service_loop.call_soon_threadsafe.assert_called_once_with(main.reinitialize_translator_compat)
        assert client.post('/api/config', json={'translation': {'self_correction_mode': 'bad'}}).status_code == 400
        assert client.post('/api/config', json={'translation': {'self_asr_glossary_fix_enabled': 'yes'}}).status_code == 400
        assert config.SELF_CORRECTION_MODE == 'rules_llm'
        assert config.SELF_ASR_GLOSSARY_FIX_ENABLED is True
    finally:
        web._restore_runtime_config(original_config)


def test_panel_renders_diff_and_undo_controls():
    client = web.app.test_client()
    html = client.get('/panel').get_data(as_text=True)
    assert 'id="correction-undo"' in html
    assert 'id="self-correction" class="correction-controls" hidden' in html
    assert 'createElement(token.op' in html
    assert '/api/self-correction/undo' in html
    assert 'id="pending-original"' in html and 'id="self-confirm-mode"' in html


def test_pending_vad_continuation_and_undo_never_translate(runtime, monkeypatch):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', True)

    async def run():
        callback = runtime.callback
        callback.loop = asyncio.get_running_loop()
        client = web.app.test_client()
        emit(runtime, '我吃苹果。')
        first = callback.pending_payload()
        emit(runtime, '修正识别')
        assert callback.pending_payload()['pending_correction']['status'] == 'waiting'
        assert callback._continuation.deadline - recognition.time.monotonic() == pytest.approx(15, abs=.1)
        callback.on_session_stopped()
        callback.on_session_started()
        emit(runtime, '把苹果')
        emit(runtime, '改成', final=False)
        emit(runtime, '改成梨')
        updated = callback.pending_payload()
        assert updated['pending_id'] == first['pending_id']
        assert updated['pending'] == '我吃梨。'
        assert updated['pending_revision'] == 2 and updated['pending_correction']['can_undo']
        assert {'op': 'insert', 'text': '梨'} in updated['pending_correction']['diff']
        emit(runtime, '再喝茶。')
        body = {'target': 'pending', 'pending_id': first['pending_id'], 'revision': 2}
        assert client.post('/api/self-correction/undo', json=body).status_code == 409
        body['revision'] = 3
        assert client.post('/api/self-correction/undo', json=body).status_code == 200
        assert callback.pending_payload()['pending'] == '我吃苹果。再喝茶。'
        assert callback.pending_payload()['pending_revision'] == 4
        assert not runtime.state.translation_api.calls
        assert not chatbox(runtime)
    asyncio.run(run())


@pytest.mark.parametrize('change', [None, 'append', 'clear', 'disable'])
def test_pending_llm_edit_is_fenced_by_draft_id_revision_and_generation(runtime, monkeypatch, change):
    monkeypatch.setattr(config, 'SELF_CONFIRM_BEFORE_SEND', True)
    monkeypatch.setattr(config, 'SELF_CORRECTION_MODE', 'rules_llm')
    entered, release = Event(), Event()

    def request(text, instruction):
        assert (text, instruction) == ('我吃苹果。', '苹果这处需要更正为梨')
        entered.set()
        assert release.wait(3)
        return llm_answer()

    runtime.state.translation_api.request_correction_json = request

    async def run():
        callback = runtime.callback
        callback.loop = asyncio.get_running_loop()
        emit(runtime, '我吃苹果。')
        emit(runtime, '修正识别，苹果这处需要更正为梨')
        try:
            await asyncio.to_thread(entered.wait, 3)
            assert entered.is_set() and callback.pending_payload()['pending_correction']['status'] == 'processing'
            tasks = [task for task in asyncio.all_tasks() if task.get_coro().__name__ == '_edit_pending_with_llm']
            assert len(tasks) == 1
            if change == 'append':
                emit(runtime, '然后喝茶。')
            elif change == 'clear':
                old = callback.pending_payload()
                assert callback.pending_action('clear', old['pending_id'], old['pending_revision'])
                emit(runtime, '新草稿。')
            elif change == 'disable':
                callback.set_confirm_mode(False)
        finally:
            release.set()
        await asyncio.gather(*tasks)
        assert callback.pending_payload()['pending'] == {
            None: '我吃梨。', 'append': '我吃苹果。然后喝茶。', 'clear': '新草稿。', 'disable': '',
        }[change]
        assert not runtime.state.translation_api.calls
        assert not chatbox(runtime)
    asyncio.run(run())
