// Qt treats the header as a native drag region, excluding interactive controls.
(function () {
    'use strict';

    if (!window.qt || !window.qt.webChannelTransport || typeof window.QWebChannel !== 'function') {
        return;
    }

    const DRAG_HEIGHT = 46;
    const INTERACTIVE = [
        'a[href]', 'button', 'input', 'select', 'textarea', 'label', 'summary',
        '[role="button"]', '[onclick]', '[tabindex]:not([tabindex="-1"])',
        '.toast-area .message', '.gl-select-menu', '.language-combo-menu',
    ].join(',');
    const GLYPHS = { minimize: '', maximize: '', restore: '', close: '' };
    const LABELS = {
        'zh-CN': { minimize: '最小化', maximize: '最大化', restore: '向下还原', close: '关闭' },
        en: { minimize: 'Minimize', maximize: 'Maximize', restore: 'Restore', close: 'Close' },
        ja: { minimize: '最小化', maximize: '最大化', restore: '元に戻す', close: '閉じる' },
        ko: { minimize: '최소화', maximize: '최대화', restore: '이전 크기로', close: '닫기' },
    };

    let bridge = null;
    let chrome = null;
    let maximizeButton = null;
    let maximized = false;
    let lastReport = '';
    let frame = null;
    let scan = null;
    let active = false;
    let latestState = null;
    const visibility = window.ganlanPageVisibility;

    // Keep edited or action-bearing sessions frozen. Some editors and dialogs only
    // hold their state in the DOM, even after a related network request has settled.
    let mayHaveDraft = false;
    let pendingWrites = 0;
    function protectDraft(event) {
        if (event.isTrusted) mayHaveDraft = true;
    }
    for (const type of ['input', 'change', 'submit', 'compositionstart', 'drop']) {
        document.addEventListener(type, protectDraft, true);
    }
    document.addEventListener('click', event => {
        const control = event.target.closest?.('button, [role="button"], [onclick]');
        if (control && !control.closest('.window-chrome, #app-page-nav')) protectDraft(event);
    }, true);

    const fetchPage = window.fetch;
    window.fetch = async (resource, options) => {
        const method = (options?.method ?? resource?.method ?? 'GET').toUpperCase();
        if (method === 'GET' || method === 'HEAD') return fetchPage(resource, options);
        pendingWrites++;
        try {
            return await fetchPage(resource, options);
        } finally {
            pendingWrites--;
        }
    };
    document.addEventListener('freeze', () => {
        if (bridge && Number.isInteger(latestState?.hideToken)) {
            bridge.reportFreezeReadiness(latestState.hideToken, mayHaveDraft,
                pendingWrites > 0 || window.ganlanHasPendingWork?.() !== false);
        }
    });

    function labels() {
        const lang = window.i18n && window.i18n.getCurrentLanguage ? window.i18n.getCurrentLanguage() : 'zh-CN';
        return LABELS[lang] || LABELS.en;
    }

    function button(action) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = 'window-chrome-btn' + (action === 'close' ? ' close' : '');
        el.dataset.action = action;
        el.textContent = GLYPHS[action];
        el.addEventListener('click', () => {
            if (!bridge) return;
            if (action === 'minimize') bridge.minimize();
            else if (action === 'maximize') bridge.toggleMaximize();
            else bridge.closeWindow();
        });
        return el;
    }

    function refreshLabels() {
        if (!chrome) return;
        const text = labels();
        chrome.querySelectorAll('.window-chrome-btn').forEach((el) => {
            let key = el.dataset.action;
            if (key === 'maximize' && maximized) key = 'restore';
            el.title = text[key];
            el.setAttribute('aria-label', text[key]);
        });
    }

    function setState(state) {
        if (!state) return;
        latestState = state;
        if (state.frameless && !chrome && document.readyState !== 'loading') build();
        if (chrome) renderState(state);
        visibility.setQtState(state);
    }

    function renderState(state) {
        maximized = !!state.maximized;
        chrome.classList.toggle('maximized', maximized);
        chrome.classList.toggle('inactive', state.active === false);
        maximizeButton.textContent = maximized ? GLYPHS.restore : GLYPHS.maximize;
        refreshLabels();
    }

    function report() {
        frame = null;
        if (!active) return;
        const holes = [];
        document.querySelectorAll(INTERACTIVE).forEach((el) => {
            const rect = el.getBoundingClientRect();
            if (!rect.width || !rect.height || rect.bottom <= 0 || rect.top >= DRAG_HEIGHT) return;
            // 被别的东西（比如浅色底）盖住的不算
            const x = Math.min(Math.max(rect.left + rect.width / 2, 0), window.innerWidth - 1);
            const y = Math.min(Math.max(rect.top + rect.height / 2, 0), DRAG_HEIGHT - 1);
            const top = document.elementFromPoint(x, y);
            if (!top || !(top === el || el.contains(top) || top.contains(el))) return;
            holes.push([rect.left, rect.top, rect.width, rect.height].map((v) => Math.round(v * 10) / 10));
        });
        const payload = JSON.stringify({ height: DRAG_HEIGHT, holes });
        if (payload !== lastReport) {
            lastReport = payload;
            bridge.setDragRegion(payload);
        }
    }

    function scheduleReport() {
        if (active && frame === null) frame = window.requestAnimationFrame(report);
    }

    function scanDragRegion() {
        scan = null;
        if (!active) return;
        refreshLabels();
        scheduleReport();
        scan = window.setTimeout(scanDragRegion, 1000);
    }

    function syncVisibility(visible) {
        if (visible === active) return;
        active = visible;
        if (active) {
            lastReport = '';
            scanDragRegion();
        } else {
            window.clearTimeout(scan);
            if (frame !== null) window.cancelAnimationFrame(frame);
            scan = frame = null;
        }
    }

    function build() {
        document.documentElement.classList.add('app-window');
        chrome = document.createElement('div');
        chrome.className = 'window-chrome solid';
        chrome.setAttribute('aria-hidden', 'false');
        const buttons = document.createElement('div');
        buttons.className = 'window-chrome-buttons';
        buttons.appendChild(button('minimize'));
        maximizeButton = button('maximize');
        buttons.appendChild(maximizeButton);
        buttons.appendChild(button('close'));
        chrome.appendChild(buttons);
        document.querySelector('.desktop-header').appendChild(chrome);
        refreshLabels();

        window.addEventListener('scroll', scheduleReport, { passive: true });
        window.addEventListener('resize', scheduleReport);
        document.addEventListener('ganlan:page', scheduleReport);
        visibility.subscribe(syncVisibility);
    }

    document.addEventListener('DOMContentLoaded', () => {
        if (latestState?.frameless && !chrome) {
            build();
            renderState(latestState);
        }
    });

    window.ganlanWindowChrome = { setState, refresh: scheduleReport };

    new window.QWebChannel(window.qt.webChannelTransport, (channel) => {
        bridge = channel.objects.ganlanWindow;
        if (!bridge) {
            visibility.setQtState({ visible: true });
            return;
        }
        // A signal can overtake the response to the initial state request.
        function accept(json) {
            try {
                setState(JSON.parse(json));
            } catch (_) { /* Malformed bridge state. */ }
        }
        bridge.stateChanged.connect(accept);
        bridge.state(json => {
            if (!latestState) accept(json);
        });
    });
})();
