const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function run() {
    const { origin, saved, missingInputs, spatialTarget, ocrLegacy, expectedAutoBackend, ocrOverride, hotSwitch } =
        JSON.parse(fs.readFileSync(0, 'utf8'));
    const storage = new Map(Object.entries(saved));
    const startupListeners = [];
    const requests = [];
    const noop = () => {};
    let timerId = 0;
    const autosaves = new Map();
    const makeElement = () => {
        const listeners = new Map();
        const classes = new Set();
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
            dispatchEvent: (event) => (listeners.get(event.type) || []).forEach((fn) => fn({ ...event, target: element })),
            getAttribute: () => null, setAttribute: noop, removeAttribute: noop,
            appendChild: (child) => element.options.push(child),
            querySelector: () => null, querySelectorAll: () => [], closest: () => null,
        };
        Object.defineProperty(element, 'innerHTML', { set: () => { element.options.length = 0; } });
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
            documentElement: {},
            createElement: makeElement,
            getElementById: (id) => elements.get(id) ?? null,
            querySelector: () => null,
            querySelectorAll: (selector) => selector === '.app-page' ? pages : [],
            dispatchEvent: noop,
            addEventListener: (event, listener) => {
                if (event === 'DOMContentLoaded') startupListeners.push(listener);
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
        CustomEvent: class {},
        URL,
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
    for (const filename of ['main.js', 'api-mode.js', 'tabs.js', 'pages.js']) {
        vm.runInContext(fs.readFileSync(`ui/static/js/${filename}`, 'utf8'), browser, { filename });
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

run().catch((error) => {
    // Never print response bodies, form values, or exception payloads.
    const location = error.stack?.split('\n').find((line) => /^\s+at /.test(line));
    process.stderr.write(`Browser startup assertion failed${location ? `\n${location}` : ''}\n`);
    process.exitCode = 1;
});
