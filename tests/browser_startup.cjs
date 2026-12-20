const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function run() {
    const { origin, saved, missingInputs, spatialTarget, ocrLegacy, expectedAutoBackend, ocrOverride, hotSwitch,
        resetOverlay, polling, reverseToggle } =
        JSON.parse(fs.readFileSync(0, 'utf8'));
    const storage = new Map(Object.entries(saved));
    const startupListeners = [];
    const documentListeners = new Map();
    const requests = [];
    const noop = () => {};
    let timerId = 0;
    const autosaves = new Map();
    const makeElement = () => {
        const listeners = new Map();
        const classes = new Set();
        const attributes = new Map();
        const element = {
            value: '', checked: false, className: '', dataset: {}, style: { removeProperty: noop }, options: [],
            classList: {
                add: (...names) => names.forEach((name) => classes.add(name)),
                remove: (...names) => names.forEach((name) => classes.delete(name)),
                toggle: (name, enabled = !classes.has(name)) => {
                    if (enabled) classes.add(name);
                    else classes.delete(name);
                    return enabled;
                },
                contains: (name) => classes.has(name),
            },
            addEventListener: (name, fn) => listeners.set(name, [...(listeners.get(name) || []), fn]),
            dispatchEvent: (event) => Promise.all((listeners.get(event.type) || [])
                .map((fn) => fn({ ...event, target: element }))),
            getAttribute: name => attributes.get(name) ?? null,
            setAttribute: (name, value) => attributes.set(name, String(value)),
            removeAttribute: name => attributes.delete(name),
            appendChild: (child) => element.options.push(child),
            querySelector: () => null, querySelectorAll: () => [], closest: () => null,
        };
        Object.defineProperty(element, 'innerHTML', {
            set: () => { element.options.length = 0; },
            configurable: true,
        });
        return element;
    };
    const html = fs.readFileSync('ui/templates/index.html', 'utf8');
    const elements = new Map(Array.from(html.matchAll(/\sid="([\w-]+)"/g), ([, id]) => [id, makeElement()]));
    for (const [, id] of html.matchAll(/asr_model_picker\('[^']+', '([\w-]+)'\)/g)) {
        elements.set(id, makeElement());
    }
    missingInputs.forEach((id) => elements.delete(id));
    const pages = Array.from(html.matchAll(/<div id="(page-[\w-]+)"[^>]* data-app-page="([\w-]+)"/g),
        ([, id, page]) => {
            const element = elements.get(id);
            element.dataset.appPage = page;
            return element;
        });
    storage.set('ganlan-ui-page', 'screen');

    const browser = vm.createContext({
        document: {
            body: makeElement(),
            documentElement: polling ? makeElement() : {},
            hidden: !!polling,
            readyState: polling ? 'complete' : 'loading',
            createElement: makeElement,
            getElementById: (id) => elements.get(id) ?? null,
            querySelector: selector => polling && selector === '.desktop-header' ? elements.get('window-header') : null,
            querySelectorAll: (selector) => selector === '.app-page' ? pages : [],
            dispatchEvent: event => (documentListeners.get(event.type) || []).forEach(listener => listener(event)),
            addEventListener: (event, listener) => {
                if (event === 'DOMContentLoaded') startupListeners.push(listener);
                documentListeners.set(event, [...(documentListeners.get(event) || []), listener]);
            },
        },
        localStorage: {
            get length() { return storage.size; },
            getItem: (key) => storage.get(key) ?? null,
            setItem: (key, value) => storage.set(key, String(value)),
            removeItem: (key) => storage.delete(key),
            key: (index) => Array.from(storage.keys())[index],
        },
        console: { log: noop, warn: noop, error: noop },
        fetch: async (path, options) => {
            requests.push(`${options?.method ?? 'GET'} ${path}`);
            return fetch(new URL(path, origin), options);
        },
        CustomEvent: class {
            constructor(type, { detail } = {}) { Object.assign(this, { type, detail }); }
        },
        URL,
        URLSearchParams,
        AbortController,
        setTimeout: (fn, delay) => {
            if (delay === 200) autosaves.set(++timerId, fn);
            return timerId;
        },
        clearTimeout: (id) => autosaves.delete(id),
        scrollTo: noop,
        setInterval: noop,
        addEventListener: noop,
    });
    browser.window = browser;
    if (polling) {
        elements.set('window-header', makeElement());
        await testVisiblePolling(browser, elements, polling);
        return;
    }
    for (const filename of ['main.js', 'api-mode.js', 'tabs.js', 'pages.js']) {
        vm.runInContext(fs.readFileSync(`ui/static/js/${filename}`, 'utf8'), browser, { filename });
    }
    if (reverseToggle) {
        vm.runInContext(fs.readFileSync('ui/static/js/i18n.js', 'utf8'), browser, { filename: 'i18n.js' });
        await testReverseToggle(browser, elements, html, storage, makeElement);
        return;
    }
    if (resetOverlay) {
        vm.runInContext(fs.readFileSync('ui/static/js/i18n.js', 'utf8'), browser, { filename: 'i18n.js' });
        await testVrOverlayReset(browser, elements, html, requests);
        return;
    }
    if (hotSwitch) {
        vm.runInContext(fs.readFileSync('ui/static/js/i18n.js', 'utf8'), browser, { filename: 'i18n.js' });
        await testBailian(browser, elements, html, requests, hotSwitch);
        await testMicDeviceSwitch(browser, elements, html);
        return;
    }

    assert.equal(browser.GanlanUiPages.getPage(), 'home');
    browser.GanlanUiPages.setAppPage('translate');
    assert.equal(elements.get('page-translate').hidden, false);
    assert.equal(elements.get('page-home').hidden, true);
    browser.GanlanUiPages.setAppPage('home');

    const pullStatus = browser.updateStatus;
    browser.renderServiceLifecycle = noop;

    // Keep the real configuration loaders, mode selection and POST. Stub presentation and polling.
    for (const name of ['setupLanguageComboboxes', 'decorateRestartRequiredFields', 'refreshMicDevices',
        'setupMicDeviceAutoRefresh', 'initializeCollapsibleStates', 'syncCollapsibleContainerState',
        'syncCollapsibleAccessibility', 'updateStatus', 'updateIpcStatus', 'refreshPresetList']) {
        browser[name] = noop;
    }
    const startupOrder = [];
    for (const name of ['loadAPIKeys', 'reconcileMainConfigWithServerAtStartup', 'loadConfigFromServer']) {
        const original = browser[name];
        browser[name] = (...args) => {
            startupOrder.push(name);
            return original(...args);
        };
    }
    await Promise.all(startupListeners.map((listener) => listener()));
    assert.deepEqual(startupOrder, saved.vrchat_translator_config
        ? ['loadAPIKeys', 'reconcileMainConfigWithServerAtStartup']
        : ['loadConfigFromServer', 'loadAPIKeys']);
    const configPost = requests.indexOf('POST /api/config');
    assert.ok(configPost !== -1, 'Expected a configuration POST during startup');
    assert.ok(configPost < requests.indexOf('GET /api/credentials/status'), 'Read credentials before startup POST');
    assert.equal(requests.filter((request) => request === 'POST /api/config').length, 1);
    assert.ok(requests.indexOf('POST /api/toggles') > configPost, 'Warm startup must follow credential sync');
    assert.ok(!requests.includes('POST /api/modes/start'), 'Desktop startup should not start a mode');

    const get = (path) => fetch(new URL(path, origin)).then((res) => res.json());
    assert.equal(elements.get('spatial-target-language').value, spatialTarget);
    assert.equal((await get('/api/config')).spatial.target_language, spatialTarget);
    const spatialConfig = JSON.parse(storage.get('vrchat_translator_config'));
    assert.equal(spatialConfig.spatial.target_language, spatialTarget);
    assert.ok(!('SCREEN_TARGET_LANGUAGE' in spatialConfig) && !('screen_translation' in spatialConfig));
    if (expectedAutoBackend) {
        const config = await get('/api/config');
        assert.equal(config.asr.model, '');
        assert.equal(spatialConfig.asr.model, '');
        browser.applyServerConfigPayload(config);
        assert.equal(elements.get('asr-backend').value, '');
        assert.equal(browser.chosenAsrModel('others'), expectedAutoBackend);
        const models = await get('/api/asr/models');
        assert.equal(models.effective_self, expectedAutoBackend);
        assert.equal(models.effective_others, expectedAutoBackend);
    }

    const changed = await fetch(new URL('/api/spatial-target-language', origin), {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_language: 'fr' }),
    });
    assert.ok(changed.ok);
    assert.ok(await pullStatus(), 'Status poll failed');
    assert.equal(elements.get('spatial-target-language').value, 'fr');
    assert.equal(JSON.parse(storage.get('vrchat_translator_config')).spatial.target_language, 'fr');

    const credentials = await fetch(`${origin}/api/credentials/status`);
    assert.ok(credentials.ok, 'Credential status request failed');
    assert.equal((await credentials.json()).llm.api_key_set, true);
    if (!ocrLegacy) return;

    const draft = () => JSON.parse(storage.get('vrchat_translator_config'));
    const post = (path, body) => fetch(new URL(path, origin), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }).then(res => res.json());
    const flushAutosave = async () => {
        const tasks = [...autosaves.values()];
        autosaves.clear();
        for (const fn of tasks) await fn();
        assert.equal(browser.ganlanHasPendingWork(), false, 'completed autosave must clear pending flag');
    };
    const change = (id, value, type = 'change') => {
        const input = elements.get(id);
        input.value = value;
        input.dispatchEvent({ type });
    };
    const ocrForm = async () => (await get('/api/config')).spatial;
    const api = browser.GanlanApiMode;
    const customKey = saved.screen_ocr_api_key;
    assert.equal(api.getMode(), 'custom');
    assert.equal(draft().api.bailian_ocr_model, 'qwen-vl-ocr-latest');
    assert.equal((await ocrForm()).ocr_model, 'vision-legacy');
    assert.equal(draft().spatial.ocr_base_url, 'https://vision.example/v1');
    assert.ok(!JSON.stringify(draft()).includes(customKey));

    await api.testApi('ocr');
    assert.match(elements.get('ocr-test-result').textContent, /200 OK/);
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).has_boxes, true);
    change('spatial-ocr-provider', 'local');
    await flushAutosave();
    assert.equal((await ocrForm()).ocr_provider, 'local');
    assert.equal(elements.get('spatial-ocr-cloud-fields').hidden, true);
    assert.equal(elements.get('spatial-ocr-local-hint').hidden, false);
    change('screen-ocr-api-key', '', 'input');
    await flushAutosave();
    assert.equal(storage.get('screen_ocr_api_key'), '');
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).error_code, 'ocr_not_configured');
    assert.equal(api.missingFor(false, []), null);

    change('spatial-ocr-provider', 'cloud');
    change('screen-ocr-api-key', customKey, 'input');
    await flushAutosave();
    assert.equal((await ocrForm()).ocr_provider, 'cloud');
    assert.equal(elements.get('spatial-ocr-cloud-fields').hidden, false);
    assert.ok((await post('/api/spatial-ocr-provider', { ocr_provider: 'local' })).success);
    assert.ok(await pullStatus());
    assert.equal(elements.get('spatial-ocr-provider').value, 'local');
    assert.equal(draft().spatial.ocr_provider, 'local');

    api.setMode('bailian', { user: true });
    await flushAutosave();
    assert.equal(elements.get('screen-ocr-api-key').value, '');
    assert.equal(elements.get('fg-screen-ocr-api-key').hidden, true);
    assert.equal(elements.get('api-sub-ocr').classList.contains('collapsed'), true);
    assert.equal(elements.get('fg-bailian-ocr-model').hidden, false);
    assert.equal(elements.get('bailian-ocr-key-toggle').hidden, false);
    assert.equal((await ocrForm()).ocr_model, 'qwen-vl-ocr-latest');
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).has_boxes, true);
    elements.get('bailian-ocr-key-toggle').dispatchEvent({ type: 'click' });
    assert.equal(elements.get('fg-screen-ocr-api-key').hidden, false);
    change('screen-ocr-api-key', ocrOverride, 'input');
    await flushAutosave();
    api.setMode('custom', { user: true });
    await flushAutosave();
    assert.equal((await ocrForm()).ocr_model, 'vision-legacy');
    assert.ok(elements.get('screen-ocr-api-key').value === customKey);
    assert.equal(elements.get('fg-screen-ocr-api-key').hidden, false);
    assert.equal(elements.get('bailian-ocr-key-toggle').hidden, true);
    api.setMode('bailian', { user: true });
    assert.equal(elements.get('fg-screen-ocr-api-key').hidden, false);
    assert.ok(elements.get('screen-ocr-api-key').value === ocrOverride);
    change('screen-ocr-api-key', '', 'input');
    api.setMode('custom', { user: true });
    await flushAutosave();

    await post('/api/config', { api_keys: { screen_ocr: '' } });
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).error_code, 'ocr_not_configured');
    storage.set('vrchat_translator_last_seen_boot_ms', '1');
    assert.ok(await pullStatus());
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).has_boxes, true);
    assert.equal((await ocrForm()).ocr_provider, 'local');

    const imported = await post('/api/presets/import', { data: { name: 'ocr-legacy', values: {
        api: { mode: 'custom', bailian_ocr_model: 'qwen-vl-ocr-2025-11-20' },
        screen_translation: { ocr_base_url: 'https://import.example/v1', ocr_model: 'vision-import', target_language: 'ko' },
        SPATIAL_OCR_PROVIDER: 'cloud',
    } } });
    assert.equal(imported.imported, 1);
    const preset = await get('/api/presets/ocr-legacy');
    browser.applyPresetValuesToForm(preset.values);
    browser.onSettingChange();
    await flushAutosave();
    assert.deepEqual(await ocrForm(), {
        ocr_base_url: 'https://import.example/v1', ocr_model: 'vision-import',
        ocr_provider: 'cloud', target_language: 'ko',
    });
    assert.equal(draft().api.bailian_ocr_model, 'qwen-vl-ocr-2025-11-20');
}

async function testReverseToggle(browser, elements, html, storage, makeElement) {
    assert.match(html, /id="home-target-self"[^]*?id="home-toggle-reverse-translation"[^]*?id="home-toggle-self"/);
    const post = enabled => browser.fetch('/api/reverse-translation/mode', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ enabled }),
    });
    const home = elements.get('home-toggle-reverse-translation');
    const primary = elements.get('enable-reverse-translation');
    const mirror = elements.get('others-enable-reverse-translation');
    const assertHome = enabled => {
        assert.equal(home.getAttribute('aria-pressed'), String(enabled));
        assert.equal(primary.checked, enabled);
        assert.equal(mirror.checked, enabled);
        assert.equal(JSON.parse(storage.get('vrchat_translator_config')).translation.enable_reverse_translation, enabled);
    };
    for (const key of ['reverse.label', 'reverse.on', 'reverse.off', 'reverse.error', 'confirm.compact']) {
        const labels = ['zh-CN', 'en', 'ja', 'ko'].map(lang => browser.i18n.translateForLanguage(lang, key));
        assert.equal(new Set(labels).size, 4);
        assert.ok(labels.every(label => label && label !== key));
    }
    browser.loadConfigFromLocalStorage();
    browser.saveConfig = async (_auto, _confirm, _spatial, reverseSetting) => {
        assert.equal(reverseSetting, undefined, 'Backend preference takes precedence over the old draft on startup');
        return true;
    };
    await browser.reconcileMainConfigWithServerAtStartup();
    browser.renderServiceLifecycle = () => {};
    browser.setupHomeControls();
    assertHome(false);
    await home.dispatchEvent({type: 'click'});
    assertHome(true);

    for (const [id, input, enabled] of [
        ['enable-reverse-translation', primary, false],
        ['others-enable-reverse-translation', mirror, true],
    ]) {
        const [, handler] = html.match(new RegExp(`<input [^>]*id="${id}"[^>]*onchange="([^"]+)"`));
        input.checked = enabled;
        await vm.runInContext(`(function () { return ${handler}; })`, browser).call(input);
        assertHome(enabled);
    }

    const panelHTML = await browser.fetch('/panel?role=self').then(response => response.text());
    assert.match(panelHTML, /<header><h2 data-label="panel.self"[^]*?id="self-reverse-mode"[^]*?id="self-confirm-mode"[^]*?<\/header>/);
    const panelElements = new Map(Array.from(panelHTML.matchAll(/\sid="([\w-]+)"/g), ([, id]) => [id, makeElement()]));
    panelElements.get('pending-draft').parentElement = panelElements.get('self-section');
    const panelButton = panelElements.get('self-reverse-mode');
    const reverseText = panelElements.get('reverse-trans-text');
    const panel = vm.createContext({
        document: {
            body: makeElement(), documentElement: {},
            getElementById: id => panelElements.get(id) ?? null,
            querySelectorAll: () => [], createElement: makeElement,
        },
        location: { search: '?role=self' }, URLSearchParams,
        i18n: browser.i18n, localStorage: browser.localStorage, fetch: browser.fetch,
        setTimeout: () => {}, setInterval: () => {}, addEventListener: () => {},
        console: { error: (...args) => assert.fail(args[0]) },
    });
    panel.window = panel;
    const [, script] = panelHTML.match(/<script>\s*(let isRunning[^]*?)<\/script>/);
    await vm.runInContext(script.replace('void poll();', 'globalThis.firstPoll = poll();'), panel);
    await panel.firstPoll;
    assert.equal(panelButton.getAttribute('aria-pressed'), 'true');
    assert.equal(reverseText.classList.contains('hidden'), false);
    reverseText.textContent = 'previous back-translation';
    await panelButton.dispatchEvent({type: 'click'});
    assert.equal(panelButton.getAttribute('aria-pressed'), 'false');
    assert.equal(reverseText.classList.contains('hidden'), true);
    assert.equal(reverseText.textContent, '');
    assert.equal(await browser.updateStatus(), true);
    assertHome(false);
    await panelButton.dispatchEvent({type: 'click'});
    assert.equal(reverseText.classList.contains('hidden'), false);
    assert.equal(await browser.updateStatus(), true);
    assertHome(true);

    assert.ok((await post(false)).ok);
    await panel.fetchState();
    assert.equal(panelButton.getAttribute('aria-pressed'), 'false');
    assert.equal(reverseText.classList.contains('hidden'), true);
}

async function testVrOverlayReset(browser, elements, html, requests) {
    assert.match(html, /id="vr-status-text"[^>]*>[^<]*<\/span><\/span><button type="button" class="quiet-button" id="home-reset-vr-overlay" data-i18n="home.vrReset"[^>]*>[^<]*<\/button><input [^>]*id="home-toggle-vr-overlay"/);
    const translate = browser.i18n.translateForLanguage;
    for (const key of ['home.vrReset', 'home.vrResetApplied', 'home.vrResetSaved', 'home.vrResetFailed']) {
        const labels = ['zh-CN', 'en', 'ja', 'ko'].map((language) => translate(language, key));
        assert.equal(new Set(labels).size, 4, key);
        assert.ok(labels.every((label) => label && label !== key), key);
    }

    const messages = [];
    browser.showMessage = (message, type) => messages.push([message, type]);
    browser.renderServiceLifecycle = () => {};
    const pullStatus = browser.updateStatus;
    let automaticPoll;
    browser.updateStatus = () => (automaticPoll = pullStatus());
    browser.setupHomeControls();
    const button = elements.get('home-reset-vr-overlay');
    const click = () => button.dispatchEvent({type: 'click'});
    const countPosts = () => requests.filter((request) => request === 'POST /api/vr/reset-overlay-position').length;
    const hello = async (ready, version) => {
        const response = await browser.fetch('/api/vr/hello', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ready, applied_reset_version: version}),
        });
        assert.ok(response.ok);
        return response.json();
    };

    assert.ok(await pullStatus());
    assert.equal(elements.get('vr-status-row').dataset.connected, 'false');
    const request = click();
    assert.equal(button.disabled, true);
    await click();
    await request;
    assert.ok(await automaticPoll);
    assert.equal(countPosts(), 1);
    assert.equal(button.disabled, false);
    assert.deepEqual(messages, [['已保存，下次显示时生效', 'success']]);

    await hello(false, 0);
    assert.ok(await pullStatus());
    assert.equal(elements.get('vr-status-row').dataset.connected, 'false');
    assert.equal((await hello(true, 0)).overlay_reset_version, 1);
    assert.ok(await pullStatus());
    assert.equal(elements.get('vr-status-row').dataset.connected, 'true');
    await click();
    assert.ok(await automaticPoll);
    assert.equal(countPosts(), 2);
    assert.deepEqual(messages[1], ['已保存，下次显示时生效', 'success']);
    await hello(true, 1);
    assert.ok(await pullStatus());
    assert.equal(messages.length, 2);
    await hello(true, 2);
    assert.ok(await pullStatus());
    assert.ok(await pullStatus());
    assert.deepEqual(messages[2], ['已移回视野正前方', 'success']);
    assert.equal(messages.length, 3);

    await click();
    assert.equal(countPosts(), 3);
    assert.equal(button.disabled, false);
    assert.deepEqual(messages[3], ['重置失败，请重试', 'error']);
}

async function testBailian(browser, elements, html, requests, { bailianKey, customKey }) {
    assert.match(html, /id="bailian-test-btn"[^>]*testApi\('bailian'\)/);
    assert.match(html, /id="bailian-test-result" aria-live="polite"/);
    const api = browser.GanlanApiMode;
    const button = elements.get('bailian-test-btn');
    const result = elements.get('bailian-test-result');
    assert.equal(api.getMode(), 'custom');
    assert.equal(button.disabled, true);
    await api.testApi('bailian');
    assert.equal(requests.length, 0);

    elements.get('llm-base-url').value = 'https://custom.example/v1';
    elements.get('llm-api-key').value = customKey;
    elements.get('llm-model').value = 'custom-model';
    const key = elements.get('dashscope-api-key');
    key.value = bailianKey;
    key.dispatchEvent({ type: 'input' });
    assert.equal(button.disabled, false);
    const pending = api.testApi('bailian');
    assert.equal(button.disabled, true);
    await pending;
    assert.equal(button.disabled, false);
    assert.match(result.textContent, /200 OK/);

    elements.get('bailian-llm-model').value = 'probe-model';
    const hints = new Set();
    for (const language of ['zh-CN', 'en', 'ja', 'ko']) {
        browser.i18n.setLanguage(language, { persist: false });
        for (const intl of [false, true]) {
            elements.get('use-international-endpoint').checked = intl;
            await api.testApi('bailian');
            assert.match(result.textContent, /HTTP 401/);
            const endpoint = intl ? 'dashscope-intl.aliyuncs.com' : 'dashscope.aliyuncs.com';
            const hint = browser.i18n.translateForLanguage(language, 'api.bailian.unauthorized', { endpoint });
            assert.ok(hint.includes(endpoint) && hint.includes('Model Studio'));
            assert.ok(result.textContent.includes(hint), 'Expected the localized hint for the tested endpoint');
            hints.add(hint.replace(endpoint, ''));
        }
    }
    assert.equal(hints.size, 4);
}

async function testMicDeviceSwitch(browser, elements, html) {
    const selectMarkup = html.match(/<select[^>]* id="mic-device"[^>]*>/)[0];
    assert.match(selectMarkup, /onchange="onMicDeviceChange\(this\)"/);
    assert.ok(!selectMarkup.includes('data-restart-required'));
    const mic = elements.get('mic-device');
    const pending = [];
    const sent = [];
    browser.fetch = async (path, options) => {
        if (path === '/api/audio/input-devices') {
            return { ok: true, json: async () => ({ devices: [], selected_id: 'mic-old' }) };
        }
        assert.equal(path, '/api/config');
        assert.equal(options.method, 'POST');
        sent.push(JSON.parse(options.body));
        return new Promise((resolve) => pending.push(resolve));
    };
    await browser.refreshMicDevices();
    assert.equal(mic.value, 'mic-old');
    mic.value = 'mic-first';
    const firstSave = browser.onMicDeviceChange(mic);
    mic.value = 'mic-unplugged';
    const secondSave = browser.onMicDeviceChange(mic);
    await browser.refreshMicDevices();
    assert.equal(mic.value, 'mic-unplugged');
    assert.ok(mic.options.some((option) => option.value === 'mic-unplugged'));
    assert.deepEqual(sent, [{ mic_control: { mic_device_id: 'mic-first' } }]);
    pending.shift()({ json: async () => ({ success: true }) });
    await firstSave;
    assert.deepEqual(sent, [
        { mic_control: { mic_device_id: 'mic-first' } },
        { mic_control: { mic_device_id: 'mic-unplugged' } },
    ]);
    pending.shift()({ json: async () => ({ success: true }) });
    await secondSave;

    mic.value = '';
    const defaultSave = browser.onMicDeviceChange(mic);
    await browser.refreshMicDevices();
    assert.equal(mic.value, '');
    assert.deepEqual(sent.at(-1), { mic_control: { mic_device_id: null } });
    pending.shift()({ json: async () => ({ success: true }) });
    await defaultSave;
}

async function testVisiblePolling(browser, elements, mode) {
    let clock = 0;
    let nextId = 0;
    const timers = new Map();
    const frames = new Map();
    const requests = [];
    const reports = [];
    const freezeReports = [];
    let signalChrome;
    let initialState;
    const qt = mode === 'qt';
    if (qt) {
        browser.qt = { webChannelTransport: {} };
        browser.QWebChannel = function (_transport, connect) {
            connect({ objects: { ganlanWindow: {
                stateChanged: { connect: callback => { signalChrome = callback; } },
                state: callback => { initialState = callback; },
                setDragRegion: payload => reports.push(payload),
                reportFreezeReadiness: (...args) => freezeReports.push(args),
            } } });
        };
    }
    browser.setTimeout = (callback, delay) => {
        const id = ++nextId;
        timers.set(id, { callback, at: clock + delay });
        return id;
    };
    browser.clearTimeout = id => timers.delete(id);
    browser.requestAnimationFrame = callback => {
        const id = ++nextId;
        frames.set(id, callback);
        return id;
    };
    browser.cancelAnimationFrame = id => frames.delete(id);
    function runFrames() {
        for (const [id, callback] of Array.from(frames)) {
            frames.delete(id);
            callback();
        }
    }
    async function advance(delay = 0) {
        const end = clock + delay;
        while (true) {
            const next = Array.from(timers).sort((a, b) => a[1].at - b[1].at)[0];
            if (!next || next[1].at > end) break;
            const [id, {callback, at}] = next;
            clock = at;
            timers.delete(id);
            callback();
            await new Promise(setImmediate);
        }
        clock = end;
        await new Promise(setImmediate);
    }
    function documentHidden(hidden) {
        browser.document.hidden = hidden;
        browser.document.dispatchEvent({ type: 'visibilitychange' });
    }
    function windowShown(visible, minimized = false) {
        signalChrome?.(JSON.stringify({ frameless: true, visible, minimized, active: true, hideToken: 7 }));
    }

    browser.fetch = (path, options) => new Promise(resolve => {
        const route = path.split('?')[0];
        assert.equal(options.method, undefined);
        assert.ok(options.signal instanceof AbortSignal);
        requests.push({ route, path, signal: options.signal, respond: data => resolve({ ok: true, json: async () => data }) });
    });
    for (const filename of ['main.js', 'window-chrome.js']) {
        vm.runInContext(fs.readFileSync(`ui/static/js/${filename}`, 'utf8'), browser, { filename });
    }
    browser.document.readyState = 'loading';
    vm.runInContext(fs.readFileSync('ui/static/js/pages.js', 'utf8'), browser, { filename: 'pages.js' });
    browser.document.readyState = 'complete';
    browser.renderServiceLifecycle = () => {};
    browser.renderLocalAsrStatus = () => {};
    browser.renderLocalTranslationStatus = () => {};
    browser.GanlanUiPages.setAppPage('translate');
    elements.get('asr-backend').value = 'local:sensevoice';
    elements.get('translation-api-type').value = 'local_llm';
    browser.localStorage.setItem('vrcx_bridge_button_visible', 'true');
    vm.runInContext("featureFlags.local_asr_ui_enabled = true; lastModeStatus.self = 'running'; startHomePolling()", browser);

    await advance();
    assert.equal(requests.length, 0);
    windowShown(true);
    documentHidden(false);
    initialState?.(JSON.stringify({frameless: true, visible: false, minimized: true}));
    await advance();
    const endpoints = [
        '/api/status', '/api/local-asr/status', '/api/local-translation/status', '/api/ipc_status',
        '/api/vrcx-bridge/status', '/api/audio/input-devices', '/api/vrchat/mic-status', '/api/audio/mic-level',
    ];
    assert.deepEqual(requests.map(({route}) => route), endpoints);
    if (qt) {
        runFrames();
        assert.equal(reports.length, 1);
    }
    await advance(6000);
    assert.equal(requests.length, endpoints.length, 'slow GETs remain single-flight');
    const stale = requests.splice(0);
    windowShown(true, true);
    if (qt) {
        assert.ok(stale.every(({signal}) => signal.aborted), 'Qt minimization pauses before visibilitychange');
        assert.equal(frames.size, 0);
    }
    documentHidden(true);
    assert.equal(timers.size, 0);
    assert.ok(stale.every(({signal}) => signal.aborted));
    await advance(6000);
    assert.equal(requests.length, 0);

    documentHidden(false);
    windowShown(true);
    // Qt and browser visibility notifications may both arrive or repeat.
    documentHidden(false);
    windowShown(true);
    await advance();
    assert.equal(requests.length, 0, 'resume waits for aborted requests to settle');
    for (const request of stale) {
        request.respond({ others_status: {enabled: true, capture_status: 'stale'}, active: true, level: 1, gain_db: 0 });
    }
    await advance();
    await advance();
    assert.equal(elements.get('others-status-text').textContent, undefined);
    assert.equal(elements.get('mic-level-bar-fill').style.width, '0%');
    assert.deepEqual(requests.map(({route}) => route).sort(), [...endpoints].sort(),
        'resume refreshes each endpoint exactly once');
    if (qt) {
        runFrames();
        assert.equal(reports.length, 2, 'resume reports even when the drag geometry matches');
    }

    for (const request of requests) {
        request.respond({ others_status: {enabled: true, capture_status: 'capturing', capture_pid: 42},
            active: true, level: 0.5, gain_db: 0 });
    }
    await advance();
    assert.match(elements.get('others-status-text').textContent, /capturing · PID 42/);
    assert.equal(elements.get('mic-level-bar-fill').style.width, '50%');
    assert.equal(timers.size, endpoints.length, 'one periodic timeout per job without 1s drag timer');
    assert.equal(Array.from(timers.values()).some(timer => timer.at === clock + 180), true);
    windowShown(false);
    documentHidden(true);
    assert.equal(timers.size, 0);
    assert.equal(frames.size, 0);

    if (qt) {
        browser.document.dispatchEvent({ type: 'freeze' });
        vm.runInContext('mainStartupComplete = true', browser);
        browser.document.dispatchEvent({ type: 'freeze' });
        // Ordinary clicks or completed auto-saves must not permanently block Discard.
        browser.document.dispatchEvent({ type: 'click', isTrusted: true, target: { closest: () => null } });
        browser.document.dispatchEvent({ type: 'freeze' });
        // Active IME composition blocks Discard until compositionend.
        browser.document.dispatchEvent({ type: 'compositionstart', isTrusted: true });
        browser.document.dispatchEvent({ type: 'freeze' });
        browser.document.dispatchEvent({ type: 'compositionend', isTrusted: true });
        browser.document.dispatchEvent({ type: 'freeze' });
        // Unsaved hot-words/terms drafts or open modal dialogs block Discard while present.
        browser.ganlanHasWordDrafts = () => true;
        browser.document.dispatchEvent({ type: 'freeze' });
        browser.ganlanHasWordDrafts = () => false;
        const originalQuery = browser.document.querySelector;
        browser.document.querySelector = (sel) => (sel === '.gl-dialog' ? {} : originalQuery(sel));
        browser.document.dispatchEvent({ type: 'freeze' });
        browser.document.querySelector = originalQuery;
        browser.ganlanHasPersonalizePending = () => true;
        browser.document.dispatchEvent({ type: 'freeze' });
        browser.ganlanHasPersonalizePending = () => false;
        browser.document.dispatchEvent({ type: 'freeze' });
        assert.deepEqual(freezeReports, [
            [7, false, true],
            [7, false, false],
            [7, false, false],
            [7, true, false],
            [7, false, false],
            [7, true, false],
            [7, true, false],
            [7, false, true],
            [7, false, false],
        ]);
    }

    const viewer = elements.get('logs-viewer');
    const children = [];
    const heightPerLine = 18;
    let scrollTop = 0;
    Object.defineProperties(viewer, {
        innerHTML: { set: () => assert.fail('Log text must stay in text nodes'), configurable: true },
    });
    Object.defineProperties(viewer, {
        firstChild: { get: () => children[0] },
        textContent: {
            get: () => children.map(node => node.data).join(''),
            set: value => children.splice(0, children.length, ...(value ? [{ data: value }] : [])),
        },
        scrollHeight: { get: () => Math.max(180, viewer.textContent.split('\n').length * heightPerLine) },
        clientHeight: { value: 180 },
        scrollTop: {
            get: () => scrollTop,
            set: value => { scrollTop = Math.min(value, viewer.scrollHeight - viewer.clientHeight); },
        },
    });
    browser.document.createDocumentFragment = () => {
        const nodes = [];
        return { nodes, appendChild: node => nodes.push(node) };
    };
    browser.document.createTextNode = data => ({
        data,
        get length() { return this.data.length; },
        remove() { children.splice(children.indexOf(this), 1); },
        deleteData(start, count) { this.data = this.data.slice(0, start) + this.data.slice(start + count); },
    });
    viewer.appendChild = fragment => children.push(...fragment.nodes);
    browser.syncCollapsibleAccessibility = () => {};
    browser.getComputedStyle = () => ({ display: 'block' });

    const logRequests = () => requests.filter(({ route }) => route === '/api/logs');
    const switchPage = page => browser.GanlanUiPages.setAppPage(page);
    const toggleLogs = () => browser.toggleCollapsible('logs-settings');
    switchPage('home');
    windowShown(true);
    documentHidden(false);
    await advance(6000);
    assert.equal(logRequests().length, 0, 'no log GET on home even when logs are expanded');
    toggleLogs();
    switchPage('system');
    await advance(6000);
    assert.equal(logRequests().length, 0, 'no log GET with the card collapsed');
    toggleLogs();
    await advance();
    const row = (i, t = i) => ({ t, line: `${i}: <a>& ${'x'.repeat(1940)}` });
    const first = logRequests()[0];
    assert.equal(logRequests().length, 1, 'opening logs fetches immediately');
    first.respond({ success: true, logs: Array.from({length: 100}, (_, i) => row(100 - i)) });
    await advance();
    assert.equal(viewer.scrollTop, viewer.scrollHeight - viewer.clientHeight);
    assert.ok(viewer.textContent.startsWith('1: <a>&'));
    assert.equal(elements.get('logs-status').textContent, '共 100 行');
    viewer.scrollTop = 50 * heightPerLine;
    const selectedLine = () => viewer.textContent.split('\n')[Math.floor(viewer.scrollTop / heightPerLine)];
    const before = selectedLine();
    const oldTail = children.at(-1);
    await advance(2000);
    assert.match(logRequests()[1].path, /after_ts=100/);
    logRequests()[1].respond({ success: true, logs: [row(101, 100), row(100)] });
    await advance();
    assert.equal(children.at(-2), oldTail, 'existing text nodes are reused');
    assert.equal(viewer.scrollTop, 50 * heightPerLine);
    assert.equal(selectedLine(), before);
    assert.equal(elements.get('logs-status').textContent, '共 101 行');

    await advance(2000);
    logRequests()[2].respond({
        success: true, logs: [...Array.from({length: 8}, (_, i) => row(109 - i)), row(101, 100), row(100)],
    });
    await advance();
    assert.ok(viewer.textContent.length <= 200000);
    assert.equal(selectedLine(), before, 'head trimming preserves the line being read');
    const lineCount = viewer.textContent.split('\n').length;
    assert.equal(elements.get('logs-status').textContent, `共 ${lineCount} 行（已截断）`);

    await advance(2000);
    const inFlight = logRequests()[3];
    switchPage('home');
    assert.equal(inFlight.signal.aborted, true);
    inFlight.respond({ success: true, logs: [row(110)] });
    await advance(6000);
    assert.equal(logRequests().length, 4);
    switchPage('system');
    await advance();
    assert.equal(logRequests().length, 5, 'returning to expanded logs fetches immediately');
    assert.match(logRequests()[4].path, /after_ts=109/);
    toggleLogs();
    assert.equal(logRequests()[4].signal.aborted, true);
    logRequests()[4].respond({ success: true, logs: [] });
    await advance(6000);
    assert.equal(logRequests().length, 5, 'folding the card cancels the active request and timer');
}

run().catch((error) => {
    // Never print response bodies, form values, or exception payloads.
    const location = error.stack?.split('\n').find((line) => /^\s+at /.test(line));
    process.stderr.write(`Browser startup assertion failed${location ? `\n${location}` : ''}\n`);
    process.exitCode = 1;
});
