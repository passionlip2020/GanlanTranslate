const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function run() {
    const { origin, saved, missingInputs, spatialTarget, ocrLegacy } = JSON.parse(fs.readFileSync(0, 'utf8'));
    const storage = new Map(Object.entries(saved));
    const startupListeners = [];
    const requests = [];
    const noop = () => {};
    let timerId = 0;
    const autosaves = new Map();
    const makeElement = () => {
        const listeners = new Map();
        const element = {
            value: '', checked: false, className: '', dataset: {}, style: { removeProperty: noop }, options: [],
            classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
            addEventListener: (name, fn) => listeners.set(name, [...(listeners.get(name) || []), fn]),
            dispatchEvent: (event) => (listeners.get(event.type) || []).forEach((fn) => fn({ ...event, target: element })),
            getAttribute: () => null, setAttribute: noop, removeAttribute: noop, appendChild: noop,
            querySelector: () => null, querySelectorAll: () => [], closest: () => null,
        };
        return element;
    };
    const html = fs.readFileSync('ui/templates/index.html', 'utf8');
    const elements = new Map(Array.from(html.matchAll(/\sid="([\w-]+)"/g), ([, id]) => [id, makeElement()]));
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
    assert.equal((await ocrForm()).ocr_model, 'qwen-vl-ocr-latest');
    assert.equal((await post('/api/custom-api/test', { kind: 'ocr' })).has_boxes, true);
    api.setMode('custom', { user: true });
    await flushAutosave();
    assert.equal((await ocrForm()).ocr_model, 'vision-legacy');
    assert.ok(elements.get('screen-ocr-api-key').value === customKey);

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

run().catch((error) => {
    // Never print response bodies, form values, or exception payloads.
    const location = error.stack?.split('\n').find((line) => /^\s+at /.test(line));
    process.stderr.write(`Browser startup assertion failed${location ? `\n${location}` : ''}\n`);
    process.exitCode = 1;
});
