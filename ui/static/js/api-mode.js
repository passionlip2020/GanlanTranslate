/**
 * 核心设置的「API 配置」（1.1.2，岚：API 可以选择两种大模式，百炼（懒人）模式及 OpenAI 兼容自定义）。
 *
 * - 百炼：只填一个阿里云百炼 Key，语音识别（Qwen-Audio-3 实时）和翻译都用它，地址固定
 *   （勾了「国际版」就是 dashscope-intl）。两个模型可以改，放在「模型」里，每次打开都是折叠的。
 * - OpenAI 兼容：语音识别 / 翻译各填各的地址、Key、模型。没填完的那一项打开时展开，
 *   填完的折叠。语音识别只用 OpenAI 兼容接口（/audio/transcriptions）——岚要求去掉「百炼实时识别」那个选择。
 *
 * 两种模式的输入框各是各的，切换模式不会把另一边填好的冲掉：
 *   百炼用 dashscope-api-key / use-international-endpoint / qwen-audio3-model / bailian-llm-model，
 *   兼容用 custom-api-* / llm-base-url / llm-api-key / llm-model / openai-compat-extra-body-json。
 * 发给后端时按当前模式取（effective()），main.js 的 saveConfig、启动检查、悬浮窗都走这里。
 * Key 只在浏览器表单里（和以前一样）。
 */
(function () {
    'use strict';

    const MODE_KEY = 'ganlan-api-mode';
    const LEGACY_PROVIDER_KEY = 'ganlan-asr-provider';
    const BAILIAN_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1';
    const BAILIAN_URL_INTL = 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1';
    const BAILIAN_CONSOLE = 'https://bailian.console.aliyun.com/';
    const BAILIAN_CONSOLE_INTL = 'https://modelstudio.console.alibabacloud.com/';
    const BAILIAN_EXTRA_BODY = '{"enable_thinking": false}';
    const DEFAULT_MODELS = {
        asr: 'qwen-audio-3.1-asr-flash-streaming',
        llm: 'qwen3.7-flash',
        ocr: 'qwen3.5-ocr',
    };
    // 以前的默认模型（用户没改过才会是它）→ 现在的默认。2026-11 岚：「不要用这些老模型了」
    const OLD_DEFAULT_MODELS = {
        'qwen-audio3-model': ['qwen-audio-3.0-asr-flash-streaming', DEFAULT_MODELS.asr],
        'bailian-llm-model': ['qwen3.5-flash', DEFAULT_MODELS.llm],
    };

    function upgradeOldDefaultModels() {
        let changed = false;
        Object.entries(OLD_DEFAULT_MODELS).forEach(([id, [oldValue, newValue]]) => {
            const el = byId(id);
            if (el && el.value.trim() === oldValue) { el.value = newValue; changed = true; }
        });
        // 兼容模式里填的是百炼地址、模型也是旧默认的，一起换
        const model = byId('llm-model');
        const [oldValue, newValue] = OLD_DEFAULT_MODELS['bailian-llm-model'];
        if (model && isDashscopeUrl(val('llm-base-url')) && model.value.trim() === oldValue) {
            model.value = newValue;
            changed = true;
        }
        return changed;
    }
    const SUBS = ['asr', 'llm'];

    const byId = (id) => document.getElementById(id);
    const val = (id) => (byId(id)?.value || '').trim();
    const t = (key, params) => (window.i18n ? window.i18n.t(key, params) : key);
    const reducedMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let mode = 'bailian';
    let ready = false;
    let testingBailian = false;
    let ocrKeyMode;
    let bailianOcrKeyExpanded = false;

    function isDashscopeUrl(url) {
        return /^https?:\/\/dashscope(-intl)?\.aliyuncs\.com\b/i.test(String(url || '').trim());
    }

    function international() {
        return byId('use-international-endpoint')?.checked === true;
    }

    function bailianBaseUrl() {
        return international() ? BAILIAN_URL_INTL : BAILIAN_URL;
    }

    function ocrKeyStorage() {
        return mode === 'bailian' ? 'bailian_ocr_api_key' : 'screen_ocr_api_key';
    }

    function loadOcrKey() {
        const input = byId('screen-ocr-api-key');
        if (!input || ocrKeyMode === mode) return;
        input.value = localStorage.getItem(ocrKeyStorage()) ?? '';
        input.type = 'password';
        bailianOcrKeyExpanded = mode === 'bailian' && Boolean(input.value.trim());
        ocrKeyMode = mode;
        window.updateSecretVisibilityToggleState?.(byId('screen-ocr-api-key-visibility-toggle'), input);
    }

    function ocrProvider() {
        return val('spatial-ocr-provider') === 'local' ? 'local' : 'cloud';
    }

    function ocrKeyUpdate() {
        const value = val('screen-ocr-api-key');
        return value || (localStorage.getItem(ocrKeyStorage()) !== null ? '' : undefined);
    }

    // ---------- 当前模式实际用的值 ----------

    function usesBailianAsr() {
        return mode === 'bailian';
    }

    /**
     * 兼容模式里语音识别填的是百炼地址 + 实时流式模型（…-streaming / …-realtime）：这种模型没有 HTTP 接口，
     * 改走百炼实时识别（和百炼模式一样，有半句、热词），Key 用这一块填的，国际版看地址。不是这种情况返回 null。
     */
    function compatRealtimeAsr() {
        if (mode !== 'custom') return null;
        const url = val('custom-api-base-url');
        const model = val('custom-api-model');
        if (!isDashscopeUrl(url) || !/(streaming|realtime)/i.test(model)) return null;
        const backend = /^qwen3-asr-/i.test(model) ? 'qwen'
            : /^fun-asr-/i.test(model) ? 'dashscope' : 'qwen_audio3';
        return { backend, model, key: val('custom-api-key'), international: /dashscope-intl/i.test(url) };
    }

    function effective(explicit = val('asr-backend')) {
        const dashscopeKey = val('dashscope-api-key');
        const realtime = explicit ? null : compatRealtimeAsr();
        const plan = {
            mode,
            asrBackend: explicit || realtime?.backend || (usesBailianAsr() ? 'qwen_audio3' : 'custom_stt'),
            dashscopeKey,
            asrModel: realtime ? realtime.model : (val('qwen-audio3-model') || DEFAULT_MODELS.asr),
            // 发给后端的百炼 Key / 国际版（兼容模式走百炼实时识别时用语音识别那块的）
            asrDashscopeKey: realtime ? realtime.key : dashscopeKey,
            international: realtime ? realtime.international : international(),
            asrRealtime: Boolean(realtime),
        };
        if (mode === 'bailian') {
            plan.llm = { baseUrl: bailianBaseUrl(), model: val('bailian-llm-model') || DEFAULT_MODELS.llm, key: dashscopeKey, extraBody: BAILIAN_EXTRA_BODY };
            plan.ocr = { baseUrl: bailianBaseUrl(), model: val('bailian-ocr-model') || DEFAULT_MODELS.ocr, key: val('screen-ocr-api-key') };
        } else {
            plan.llm = { baseUrl: val('llm-base-url'), model: val('llm-model'), key: val('llm-api-key'), extraBody: val('openai-compat-extra-body-json') };
            plan.ocr = { baseUrl: val('screen-ocr-base-url'), model: val('screen-ocr-model'), key: val('screen-ocr-api-key') };
        }
        return plan;
    }

    function subComplete(name) {
        if (name === 'asr') return Boolean(val('custom-api-base-url') && val('custom-api-key') && val('custom-api-model'));
        if (name === 'llm') return Boolean(val('llm-base-url') && val('llm-api-key') && val('llm-model'));
        return false;
    }

    function modeComplete() {
        if (mode === 'bailian') return Boolean(val('dashscope-api-key'));
        return SUBS.every(subComplete);
    }

    /** 「分析错误」用：现在哪几个 Key 填了 */
    function keysFilled() {
        if (mode === 'bailian') {
            const has = Boolean(val('dashscope-api-key'));
            return { asr: has, llm: has };
        }
        return { asr: subComplete('asr'), llm: Boolean(val('llm-api-key')) };
    }

    // ---------- 画界面 ----------

    function placeIndicator(animate) {
        const bar = byId('api-mode-switch');
        const indicator = bar?.querySelector('.api-mode-indicator');
        const active = bar?.querySelector(`.api-mode-btn[data-api-mode="${mode}"]`);
        if (!indicator || !active || !bar.offsetWidth) return;
        if (!animate) bar.classList.remove('indicator-ready');
        indicator.style.width = `${active.offsetWidth}px`;
        indicator.style.transform = `translateX(${active.offsetLeft - 4}px)`;
        if (!bar.classList.contains('indicator-ready')) {
            void indicator.offsetWidth;
            requestAnimationFrame(() => bar.classList.add('indicator-ready'));
        }
    }

    function showPanel(panel, show, animate) {
        if (!panel) return;
        if (panel._anim) { panel._anim.cancel(); panel._anim = null; }
        if (!show) {
            panel.hidden = true;
            return;
        }
        const wasHidden = panel.hidden;
        panel.hidden = false;
        if (animate && wasHidden && !reducedMotion() && panel.animate) {
            panel._anim = panel.animate([
                { opacity: 0, transform: 'translateY(6px)' },
                { opacity: 1, transform: 'none' },
            ], { duration: 260, easing: 'cubic-bezier(0.2, 0.7, 0.2, 1)' });
            panel._anim.onfinish = () => { panel._anim = null; };
        }
    }

    function setBadge(el, complete) {
        if (!el) return;
        el.className = 'api-sub-status ' + (complete ? 'is-ok' : 'is-missing');
        el.textContent = complete ? t('api.status.ok') : t('api.status.missing');
    }

    function summarize() {
        updateBailianTestButton();
        const llmModel = val('bailian-llm-model') || DEFAULT_MODELS.llm;
        const asrModel = val('qwen-audio3-model') || DEFAULT_MODELS.asr;
        const modelsSummary = byId('bailian-models-summary');
        if (modelsSummary) modelsSummary.textContent = [asrModel, llmModel].join(' · ');

        const asrSummary = byId('api-sub-asr-summary');
        if (asrSummary) asrSummary.textContent = val('custom-api-model') || t('api.status.notSet');
        const llmSummary = byId('api-sub-llm-summary');
        if (llmSummary) llmSummary.textContent = val('llm-model') || t('api.status.notSet');
        SUBS.forEach((name) => setBadge(byId(`api-sub-${name}-status`), subComplete(name)));
        renderOcr();

        const address = byId('bailian-address');
        if (address) address.textContent = international() ? 'dashscope-intl.aliyuncs.com' : 'dashscope.aliyuncs.com';
        const link = byId('bailian-console-link');
        if (link) link.href = international() ? BAILIAN_CONSOLE_INTL : BAILIAN_CONSOLE;

        const cardSummary = byId('api-card-summary');
        if (cardSummary) {
            const complete = modeComplete();
            const name = mode === 'bailian' ? t('api.mode.bailian') : t('api.mode.custom');
            let state;
            if (mode === 'bailian') {
                state = complete ? t('api.status.ready') : t('api.status.needKey');
            } else {
                const done = SUBS.filter(subComplete).length;
                state = complete ? t('api.status.ready') : t('api.status.partial', { done, total: SUBS.length });
            }
            cardSummary.textContent = `${name} · ${state}`;
            cardSummary.classList.toggle('is-missing', !complete);
        }
    }

    function renderOcr() {
        const local = ocrProvider() === 'local';
        const bailian = mode === 'bailian';
        const plan = effective();
        const visibility = {
            'spatial-ocr-cloud-fields': local,
            'spatial-ocr-local-hint': !local,
            'fg-bailian-ocr-model': !bailian,
            'fg-custom-ocr-model': bailian,
            'bailian-ocr-key-toggle': !bailian,
            'fg-screen-ocr-api-key': bailian && !bailianOcrKeyExpanded,
            'bailian-ocr-key-hint': !bailian,
        };
        Object.entries(visibility).forEach(([id, hidden]) => {
            const el = byId(id);
            if (el) el.hidden = hidden;
        });
        const summary = byId('api-sub-ocr-summary');
        byId('bailian-ocr-key-toggle')?.setAttribute('aria-expanded', String(bailianOcrKeyExpanded));
        const test = byId('ocr-test-btn');
        const complete = Boolean(plan.ocr.baseUrl && plan.ocr.model && (plan.ocr.key || (bailian && plan.dashscopeKey)));
        if (summary) summary.textContent = local ? t('api.ocrLocal') : plan.ocr.model || t('api.status.notSet');
        if (test) test.disabled = local || !complete;
        setBadge(byId('api-sub-ocr-status'), local || complete);
    }

    function render(animate) {
        loadOcrKey();
        document.querySelectorAll('#api-mode-switch .api-mode-btn').forEach((btn) => {
            const active = btn.dataset.apiMode === mode;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-checked', active ? 'true' : 'false');
        });
        syncAsrPanels(animate);
        const hiddenMode = byId('api-mode');
        if (hiddenMode) hiddenMode.value = mode;
        placeIndicator(animate);
        summarize();
    }

    function syncAsrPanels(animate = false) {
        const plan = effective();
        const models = [plan.asrBackend, val('others-asr-backend') || plan.asrBackend];
        const needsCustom = models.some(model => model === 'custom_stt' || model === 'custom_audio');
        const needsBailian = !plan.asrRealtime && models.some(model => ['qwen', 'qwen_audio3', 'dashscope'].includes(model));
        showPanel(byId('api-panel-bailian'), mode === 'bailian' || needsBailian, animate);
        showPanel(byId('api-panel-custom'), mode === 'custom' || needsCustom, animate);
        for (const section of byId('api-panel-custom')?.querySelectorAll('[data-api-sub]') || []) {
            section.hidden = mode !== 'custom' && section.dataset.apiSub !== 'asr';
        }
        window.updateAsrOptionsForInternational?.(plan.international);
    }

    function afterChange() {
        syncAsrPanels();
        window.renderLocalAsrStatus?.();
        if (typeof window.updateDashscopeKeyFieldState === 'function') window.updateDashscopeKeyFieldState();
        if (typeof window.onSettingChange === 'function') window.onSettingChange();
    }

    function setMode(next, options = {}) {
        const value = next === 'custom' ? 'custom' : 'bailian';
        const changed = value !== mode;
        mode = value;
        try { localStorage.setItem(MODE_KEY, mode); } catch (e) { /* ignore */ }
        render(options.animate !== false && changed);
        if (changed && options.user) {
            if (mode === 'custom') collapseSubsByCompleteness();
            else if (val('dashscope-api-key')) setCollapsed('api-sub-ocr', true);
            afterChange();
        }
    }

    // ---------- 折叠 ----------

    function setCollapsed(id, collapsed) {
        const content = byId(id);
        if (!content) return;
        const isCollapsed = content.classList.contains('collapsed');
        if (isCollapsed === collapsed) return;
        content.classList.toggle('collapsed', collapsed);
        content.style.removeProperty('max-height');
        if (typeof window.updateCollapsibleIcon === 'function') window.updateCollapsibleIcon(byId(`${id}-icon`), collapsed);
        if (typeof window.syncCollapsibleContainerState === 'function') window.syncCollapsibleContainerState(content);
        if (typeof window.syncCollapsibleAccessibility === 'function') window.syncCollapsibleAccessibility(content);
    }

    function collapseSubsByCompleteness() {
        SUBS.forEach((name) => setCollapsed(`api-sub-${name}`, subComplete(name)));
    }

    /** 打开页面、读完配置和 Key 之后调一次：填好的折叠，没填的展开；「模型」每次都折叠 */
    function onConfigReady() {
        ready = true;
        render(false);
        setCollapsed('bailian-models', true);
        collapseSubsByCompleteness();
        if (mode === 'bailian' && val('dashscope-api-key')) setCollapsed('api-sub-ocr', true);
        setCollapsed('api-keys', modeComplete());
        if (pendingModelUpgrade) {
            pendingModelUpgrade = false;
            render(false);
            afterChange();   // 存浏览器 + 推给后端
        }
        if (pendingMigrationNotice) {
            pendingMigrationNotice = false;
            // 马上存回浏览器，下次打开不再提示
            if (typeof window.saveConfigToLocalStorage === 'function') window.saveConfigToLocalStorage();
            setTimeout(() => {
                if (typeof window.showMessage === 'function') window.showMessage(t('api.msg.asrMovedToBailian'), 'warning');
            }, 600);
        }
    }

    /** 启动检查发现少填了：展开所在的地方，把框标红 */
    function reveal(ids) {
        const list = (Array.isArray(ids) ? ids : [ids]).filter(Boolean);
        if (!list.length) return;
        if (byId('api-keys')?.classList.contains('collapsed') && typeof window.toggleCollapsible === 'function') {
            window.toggleCollapsible('api-keys');
        }
        list.forEach((id) => {
            const input = byId(id);
            if (!input) return;
            const content = input.closest('.collapsible-content.collapsed');
            if (content && content.id && content.id !== 'api-keys') window.toggleCollapsible(content.id);
        });
        if (typeof window.highlightInput === 'function') list.forEach(window.highlightInput);
        const first = byId(list[0]);
        if (first) setTimeout(() => first.scrollIntoView({ block: 'center', behavior: reducedMotion() ? 'auto' : 'smooth' }), 80);
    }

    /** 启动前检查：返回第一个缺的输入框 id 和提示，不缺返回 null */
    function missingFor(translationNeeded, asrModels = []) {
        const needsLlm = translationNeeded && val('translation-api-type') !== 'local_llm';
        const plan = effective();
        const needsDashscope = asrModels.some(model => ['qwen', 'qwen_audio3', 'dashscope'].includes(model));
        const dashscopeInput = needsDashscope && plan.asrRealtime ? 'custom-api-key' : 'dashscope-api-key';
        if ((needsDashscope && !plan.asrDashscopeKey)
            || (mode === 'bailian' && needsLlm && !val('dashscope-api-key'))) {
            return { id: dashscopeInput, message: t('api.msg.needBailianKey') };
        }
        const groups = [];
        if (asrModels.some(model => model === 'custom_stt' || model === 'custom_audio')) {
            groups.push(['api.sub.asr', [['custom-api-base-url', 'label.customApiBaseUrl'], ['custom-api-key', 'label.customApiKey'], ['custom-api-model', 'label.customApiModel']]]);
        }
        if (needsLlm && mode === 'custom') groups.push(['api.sub.llm', [['llm-base-url', 'label.llmBaseUrl'], ['llm-api-key', 'label.llmKey'], ['llm-model', 'label.llmModel']]]);
        for (const [part, fields] of groups) {
            for (const [id, key] of fields) {
                if (!val(id)) return { id, message: t('api.msg.needField', { part: t(part), field: t(key) }) };
            }
        }
        return null;
    }

    // ---------- 存取 ----------

    let pendingMigrationNotice = false;
    let pendingModelUpgrade = false;

    function serialize() {
        return {
            mode,
            bailian_llm_model: val('bailian-llm-model') || DEFAULT_MODELS.llm,
            bailian_ocr_model: val('bailian-ocr-model') || DEFAULT_MODELS.ocr,
        };
    }

    function setInput(id, value) {
        const el = byId(id);
        if (el && typeof value === 'string' && value.trim()) el.value = value.trim();
    }

    function customAsrFilled() {
        return Boolean(val('custom-api-base-url') && val('custom-api-model'));
    }

    // 以前（1.1.1 及以前）没有「模式」：识别用的是自定义接口才算兼容模式，其余都归百炼
    // （识别用百炼、翻译用别家的老配置：兼容模式里已经不能用百炼识别了，归到百炼最不容易坏；别家的设置留在兼容那边）
    function inferFromLegacy() {
        let legacyProvider = '';
        try { legacyProvider = localStorage.getItem(LEGACY_PROVIDER_KEY) || ''; } catch (e) { /* ignore */ }
        const backend = val('asr-backend');
        const customAsr = legacyProvider === 'openai' || backend === 'custom_stt' || backend === 'custom_audio';
        if (isDashscopeUrl(val('llm-base-url')) && val('llm-model')) setInput('bailian-llm-model', val('llm-model'));
        if (isDashscopeUrl(val('screen-ocr-base-url'))) setInput('bailian-ocr-model', val('screen-ocr-model'));
        return customAsr ? 'custom' : 'bailian';
    }

    /** loadConfigFromLocalStorage 读到的 config.api（可能没有） */
    function restore(api) {
        if (api && typeof api === 'object' && (api.mode === 'bailian' || api.mode === 'custom')) {
            setInput('bailian-llm-model', api.bailian_llm_model);
            if (upgradeOldDefaultModels()) pendingModelUpgrade = true;
            mode = api.mode;
            // 1.1.2 测试版里兼容模式能选「百炼实时识别」；去掉之后，用着它又没填自定义识别接口的，换到百炼模式免得识别用不了
            if (mode === 'custom' && api.custom_asr_provider === 'bailian' && !customAsrFilled()) {
                mode = 'bailian';
                pendingMigrationNotice = true;
            }
        } else {
            let stored = '';
            try { stored = localStorage.getItem(MODE_KEY) || ''; } catch (e) { /* ignore */ }
            const guess = inferFromLegacy();
            mode = stored === 'custom' || stored === 'bailian' ? stored : guess;
        }
        setInput('bailian-ocr-model', api?.bailian_ocr_model);
        try { localStorage.setItem(MODE_KEY, mode); } catch (e) { /* ignore */ }
        render(false);
    }

    /** 读了预设（隐藏的 api-mode 被改了）之后 */
    function syncFromForm() {
        const hiddenMode = val('api-mode');
        if (hiddenMode === 'bailian' || hiddenMode === 'custom') mode = hiddenMode;
        try { localStorage.setItem(MODE_KEY, mode); } catch (e) { /* ignore */ }
        render(true);
    }

    /**
     * 后端发回来的配置（对账时服务器较新）里是「实际用的值」。百炼模式下那是百炼的地址，
     * 不能写进兼容模式的框：先记下兼容的框，写完再放回去，模型名记到百炼那边。
     */
    function snapshotCustomFields() {
        if (mode !== 'bailian') {
            // 兼容模式走百炼实时识别时，后端存的模型、国际版是语音识别那块的，不能写进百炼那边的框
            if (!compatRealtimeAsr()) return null;
            return {
                kind: 'bailian-asr',
                values: { 'qwen-audio3-model': byId('qwen-audio3-model')?.value ?? '' },
                checked: { 'use-international-endpoint': byId('use-international-endpoint')?.checked ?? false },
            };
        }
        const ids = ['llm-base-url', 'llm-model', 'openai-compat-extra-body-json'];
        const values = {};
        ids.forEach((id) => { values[id] = byId(id)?.value ?? ''; });
        return { kind: 'custom', values, checked: {} };
    }

    function absorbServerConfig(config, snap) {
        if (snap) {
            if (snap.kind === 'custom') {
                const llmBase = config?.translation?.llm_base_url;
                if (isDashscopeUrl(llmBase)) setInput('bailian-llm-model', config.translation.llm_model);
            }
            Object.entries(snap.values || {}).forEach(([id, value]) => { const el = byId(id); if (el) el.value = value; });
            Object.entries(snap.checked || {}).forEach(([id, value]) => { const el = byId(id); if (el) el.checked = value; });
        }
        const ocr = config?.spatial;
        if (ocr && (config.api?.mode === mode || !config.api?.mode)) {
            if (mode === 'bailian' && isDashscopeUrl(ocr.ocr_base_url)) {
                setInput('bailian-ocr-model', ocr.ocr_model);
            } else if (mode === 'custom') {
                for (const [id, value] of [['screen-ocr-base-url', ocr.ocr_base_url], ['screen-ocr-model', ocr.ocr_model]]) {
                    const input = byId(id);
                    if (input && typeof value === 'string') input.value = value;
                }
            }
        }
        render(false);
    }

    function resetBailianModels() {
        byId('qwen-audio3-model').value = DEFAULT_MODELS.asr;
        byId('bailian-llm-model').value = DEFAULT_MODELS.llm;
        if (byId('bailian-ocr-model')) byId('bailian-ocr-model').value = DEFAULT_MODELS.ocr;
        summarize();
        afterChange();
        if (typeof window.showMessage === 'function') window.showMessage(t('api.msg.modelsReset'), 'success');
    }

    function updateBailianTestButton() {
        const button = byId('bailian-test-btn');
        if (button) button.disabled = testingBailian || !val('dashscope-api-key');
    }

    async function testApi(kind) {
        const bailian = kind === 'bailian';
        const out = byId(kind === 'asr' ? 'custom-api-test-result' : `${kind}-test-result`);
        const plan = bailian ? null : effective();
        let target;
        if (bailian) {
            target = { baseUrl: bailianBaseUrl(), key: val('dashscope-api-key'), model: val('bailian-llm-model') || DEFAULT_MODELS.llm };
            if (testingBailian || !target.key) return;
            testingBailian = true;
            updateBailianTestButton();
        } else if (kind === 'asr') {
            target = { baseUrl: val('custom-api-base-url'), key: val('custom-api-key'), model: val('custom-api-model') };
        } else {
            target = kind === 'ocr' ? plan.ocr : plan.llm;
        }
        const body = { kind: bailian ? 'llm' : kind, base_url: target.baseUrl, api_key: target.key, model: target.model };
        if (kind === 'ocr') Object.assign(body, { mode: plan.mode, dashscope_key: plan.dashscopeKey });
        if (out) {
            out.style.removeProperty('color');
            out.className = out.className.replace(/\s?api-test-(ok|fail)/g, '');
            out.textContent = t('api.msg.testing');
        }
        try {
            const resp = await fetch('/api/custom-api/test', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
            const data = await resp.json();
            if (!out) return;
            if (data.success) {
                out.classList.add('api-test-ok');
                out.textContent = `✓ ${data.status_code || 200} OK` + (data.realtime ? ` · ${t('api.msg.asrRealtime')}` : '');
                if (kind === 'ocr') {
                    out.textContent += ' · ' + (data.has_boxes
                        ? t('api.ocrProbeBoxes', { count: data.box_count }) : t('api.ocrProbeNoBoxes'));
                }
            } else {
                out.classList.add('api-test-fail');
                const code = data.status_code ? `HTTP ${data.status_code}` : '';
                let message;
                if (bailian) {
                    const endpoint = new URL(target.baseUrl).hostname;
                    message = t(data.status_code === 401 ? 'api.bailian.unauthorized' : 'api.bailian.testFailed', { endpoint });
                } else if (kind === 'ocr') {
                    message = t(data.error_code === 'ocr_probe_mismatch' ? 'api.ocrProbeMismatch' : 'api.ocrProbeFailed');
                } else {
                    message = (data.message || data.snippet || '').slice(0, 120);
                }
                out.textContent = `✗ ${code} ${message}`;
            }
        } catch (err) {
            if (out) {
                out.classList.add('api-test-fail');
                const message = bailian
                    ? t('api.bailian.testFailed', { endpoint: new URL(target.baseUrl).hostname })
                    : kind === 'ocr' ? t('api.ocrProbeFailed') : (err.message || err);
                out.textContent = `✗ ${message}`;
            }
        } finally {
            if (bailian) {
                testingBailian = false;
                updateBailianTestButton();
            }
        }
    }

    // ---------- 事件 ----------

    document.querySelectorAll('#api-mode-switch .api-mode-btn').forEach((btn) => {
        btn.addEventListener('click', () => setMode(btn.dataset.apiMode, { user: true }));
    });
    byId('api-mode-switch')?.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        setMode(mode === 'bailian' ? 'custom' : 'bailian', { user: true });
        byId('api-mode-switch').querySelector(`[data-api-mode="${mode}"]`)?.focus();
    });
    // 填的时候更新右边的「已填写 / 未填写」
    byId('api-keys')?.addEventListener('input', () => { if (ready) summarize(); });
    byId('api-keys')?.addEventListener('change', () => { if (ready) summarize(); });
    byId('dashscope-api-key')?.addEventListener('input', updateBailianTestButton);
    ['bailian-llm-model', 'bailian-ocr-model', 'screen-ocr-base-url', 'screen-ocr-model'].forEach((id) => {
        byId(id)?.addEventListener('change', () => afterChange());
    });
    byId('bailian-ocr-key-toggle')?.addEventListener('click', () => {
        bailianOcrKeyExpanded = !bailianOcrKeyExpanded;
        renderOcr();
    });
    byId('screen-ocr-api-key')?.addEventListener('input', (event) => {
        localStorage.setItem(ocrKeyStorage(), event.target.value.trim());
        renderOcr();
        afterChange();
    });
    byId('spatial-ocr-provider')?.addEventListener('change', (event) => {
        renderOcr();
        window.onSpatialOcrProviderChange?.(event.target.value);
    });
    window.addEventListener('resize', () => placeIndicator(false));
    document.addEventListener('i18n:languageChanged', () => { render(false); });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => placeIndicator(false));
    // API 卡片收着的时候量不到宽度，展开时再放一次滑块
    byId('api-keys-card')?.addEventListener('click', () => requestAnimationFrame(() => placeIndicator(false)));

    // 先按存过的模式把界面摆好（配置读完后 restore 会再来一次）
    try {
        const stored = localStorage.getItem(MODE_KEY);
        if (stored === 'custom' || stored === 'bailian') mode = stored;
    } catch (e) { /* ignore */ }
    render(false);

    window.GanlanApiMode = {
        DEFAULT_MODELS,
        BAILIAN_EXTRA_BODY,
        getMode: () => mode,
        setMode,
        effective,
        ocrProvider,
        ocrKeyUpdate,
        renderOcr,
        usesBailianAsr,
        compatRealtimeAsr,
        keysFilled,
        modeComplete,
        subComplete,
        missingFor,
        reveal,
        serialize,
        restore,
        syncFromForm,
        syncAsrPanels,
        snapshotCustomFields,
        absorbServerConfig,
        onConfigReady,
        resetBailianModels,
        testApi,
        testLlm: () => testApi('llm'),
        isDashscopeUrl,
    };
})();
