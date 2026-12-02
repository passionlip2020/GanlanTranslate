/**
 * 自我翻译页的「仅识别 / 识别 + 翻译」按钮。
 * （以前这里还管「语音识别」卡的百炼 / OpenAI 切换，1.1.2 起换成 api-mode.js 的「API 配置」。）
 */
(function () {
    'use strict';

    const byId = (id) => document.getElementById(id);

    function syncTranslationModeControl() {
        const enableEl = byId('enable-translation');
        if (!enableEl) return;
        document.querySelectorAll('[data-simple-translation-mode]').forEach((button) => {
            const isTranslation = button.dataset.simpleTranslationMode === 'translation';
            const active = enableEl.checked === isTranslation;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
    }

    function setTranslationEnabled(enabled) {
        const enableEl = byId('enable-translation');
        if (!enableEl || enableEl.checked === enabled) {
            syncTranslationModeControl();
            return;
        }
        enableEl.checked = enabled;
        enableEl.dispatchEvent(new Event('change', { bubbles: true }));
        syncTranslationModeControl();
    }

    const enableTranslationEl = byId('enable-translation');
    if (enableTranslationEl) {
        enableTranslationEl.addEventListener('change', syncTranslationModeControl);
    }

    document.querySelectorAll('[data-simple-translation-mode]').forEach((button) => {
        button.addEventListener('click', () => {
            setTranslationEnabled(button.dataset.simpleTranslationMode === 'translation');
        });
    });

    syncTranslationModeControl();
})();
