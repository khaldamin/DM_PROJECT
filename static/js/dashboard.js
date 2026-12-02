/**
 * Cupid AI — Model Performance Dashboard Visualizer
 * Fetches live metadata from /api/model-info and /api/model-comparison,
 * renders interactive Canvas charts with responsive redraws and tooltips.
 */

let dashboardModels = [];
let dashboardBestModel = null;
let dashboardInfo = null;
let activeMetric = 'ROC-AUC';
let barHitboxes = [];

document.addEventListener('DOMContentLoaded', () => {
    initMetricTabs();
    loadBenchmarkDashboard();
    initCanvasInteractivity();
});

function initMetricTabs() {
    document.querySelectorAll('.chart-controls .tab-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            const metric = btn.dataset.metric;
            if (!metric || metric === activeMetric) return;
            activeMetric = metric;
            document.querySelectorAll('.chart-controls .tab-btn').forEach((tab) => {
                const isActive = tab === btn;
                tab.classList.toggle('active', isActive);
                tab.setAttribute('aria-selected', String(isActive));
            });
            if (dashboardModels.length > 0) {
                drawModelComparisonChart(dashboardModels, dashboardBestModel);
            }
        });
    });
}

function initCanvasInteractivity() {
    const compCanvas = document.getElementById('modelComparisonChart');
    const tooltip = document.getElementById('comparisonTooltip');

    if (compCanvas && tooltip) {
        compCanvas.addEventListener('mousemove', (event) => {
            const rect = compCanvas.getBoundingClientRect();
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            const hit = barHitboxes.find(
                (box) => x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h
            );
            if (hit) {
                tooltip.innerHTML = `<strong>${escapeHtml(hit.label)}</strong><br>${escapeHtml(hit.metric)}: <span class="tabular-nums">${hit.displayValue}</span>`;
                tooltip.style.left = `${Math.min(rect.width - 170, Math.max(8, x + 12))}px`;
                tooltip.style.top = `${Math.max(8, y - 38)}px`;
                tooltip.style.opacity = '1';
                compCanvas.style.cursor = 'pointer';
            } else {
                tooltip.style.opacity = '0';
                compCanvas.style.cursor = 'default';
            }
        });

        compCanvas.addEventListener('mouseleave', () => {
            tooltip.style.opacity = '0';
        });
    }

    if (typeof ResizeObserver !== 'undefined') {
        const observer = new ResizeObserver(() => {
            if (dashboardModels.length > 0) {
                drawModelComparisonChart(dashboardModels, dashboardBestModel);
            }
            if (dashboardInfo) {
                drawBestModelProfileChart(dashboardInfo);
            }
        });
        if (compCanvas && compCanvas.parentElement) observer.observe(compCanvas.parentElement);
        const profileCanvas = document.getElementById('bestModelProfileChart');
        if (profileCanvas && profileCanvas.parentElement) observer.observe(profileCanvas.parentElement);
    } else {
        window.addEventListener('resize', () => {
            if (dashboardModels.length > 0) drawModelComparisonChart(dashboardModels, dashboardBestModel);
            if (dashboardInfo) drawBestModelProfileChart(dashboardInfo);
        });
    }
}

async function loadBenchmarkDashboard() {
    const [infoResult, comparisonResult] = await Promise.allSettled([
        fetchBenchmarkApi('/api/model-info'),
        fetchBenchmarkApi('/api/model-comparison')
    ]);

    let bestModel = null;
    if (infoResult.status === 'fulfilled') {
        dashboardInfo = infoResult.value;
        bestModel = infoResult.value.best_model;
        dashboardBestModel = bestModel;
        renderModelInfo(infoResult.value);
        drawBestModelProfileChart(infoResult.value);
    } else {
        showModelInfoError(infoResult.reason);
    }

    if (comparisonResult.status === 'fulfilled') {
        dashboardModels = comparisonResult.value.models || [];
        renderComparison(dashboardModels, bestModel);
    } else {
        showComparisonError(comparisonResult.reason);
    }
}

async function fetchBenchmarkApi(url) {
    const response = await fetch(url);
    let data;
    try {
        data = await response.json();
    } catch (_error) {
        throw new Error(`${url} a renvoyé une réponse illisible.`);
    }
    if (!response.ok || data.success === false) {
        throw new Error(data.error || `Échec de la requête ${url} (${response.status}).`);
    }
    return data;
}

function showModelInfoError(error) {
    const message = error instanceof Error ? error.message : 'Résumé du modèle indisponible.';
    document.querySelectorAll('.kpi-value').forEach(element => {
        element.textContent = 'Indisponible';
    });
    document.querySelectorAll('.verified-model-name').forEach(element => {
        element.textContent = 'Indisponible';
    });
    const params = document.getElementById('bestModelParams');
    if (params) params.textContent = `Paramètres indisponibles : ${message}`;
}

function showComparisonError(error) {
    const message = error instanceof Error ? error.message : 'Comparaison indisponible.';
    const rows = document.getElementById('modelComparisonRows');
    if (rows) rows.innerHTML = `<tr><td colspan="7" role="alert">${escapeHtml(message)}</td></tr>`;
    const chart = document.getElementById('modelComparisonChart');
    if (chart) chart.setAttribute('aria-label', message);
}

function renderModelInfo(info) {
    const metrics = info.metrics || {};
    const percentKeys = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
    const ids = {
        'ROC-AUC': ['val_roc_auc', 'meter_roc_auc'],
        'Accuracy': ['val_accuracy', 'meter_accuracy'],
        'Precision': ['val_precision', 'meter_precision'],
        'Recall': ['val_recall', 'meter_recall'],
        'F1-Score': ['val_f1', 'meter_f1']
    };
    Object.entries(ids).forEach(([metric, [valId, meterId]]) => {
        const element = document.getElementById(valId);
        const meter = document.getElementById(meterId);
        const num = Number(metrics[metric]);
        if (element && Number.isFinite(num)) {
            element.textContent = percentKeys.includes(metric)
                ? `${(num * 100).toFixed(2)}%`
                : num.toFixed(4);
            if (meter) {
                meter.style.width = `${Math.max(0, Math.min(100, num * 100))}%`;
            }
        }
    });
    document.querySelectorAll('.verified-model-name').forEach(element => {
        element.textContent = info.best_model || 'Modèle principal';
    });
    const params = document.getElementById('bestModelParams');
    if (params) {
        params.replaceChildren();
        Object.entries(info.best_params || {}).forEach(([name, value]) => {
            const item = document.createElement('div');
            item.className = 'config-item';
            const label = document.createElement('div');
            label.className = 'config-name';
            label.textContent = name;
            const val = document.createElement('div');
            val.className = 'config-val';
            val.textContent = String(value);
            item.append(label, val);
            params.append(item);
        });
    }
}

function renderComparison(models, bestModel) {
    const tbody = document.getElementById('modelComparisonRows');
    if (!tbody) return;
    bestModel = bestModel || models.find(model => model.independently_re_evaluated)?.Model;
    dashboardBestModel = bestModel;
    tbody.replaceChildren();

    models.forEach(model => {
        const isBest = model.Model === bestModel;
        const tr = document.createElement('tr');
        if (isBest) tr.className = 'best';

        const values = [
            model.Model,
            `${(Number(model.Accuracy) * 100).toFixed(2)}%`,
            `${(Number(model.Precision) * 100).toFixed(2)}%`,
            `${(Number(model.Recall) * 100).toFixed(2)}%`,
            `${(Number(model['F1-Score']) * 100).toFixed(2)}%`,
            Number(model['ROC-AUC']).toFixed(4),
            model.independently_re_evaluated
                ? 'Réévalué depuis le modèle sauvegardé'
                : 'Valeur enregistrée ; non réévaluée indépendamment'
        ];

        values.forEach((value, index) => {
            const td = document.createElement('td');
            if (index === 0 && isBest) {
                const strong = document.createElement('strong');
                strong.textContent = `${value} (meilleur modèle)`;
                td.appendChild(strong);
            } else if (index === 6) {
                const pill = document.createElement('span');
                pill.className = model.independently_re_evaluated ? 'pill pill-success' : 'pill pill-neutral';
                pill.textContent = value;
                td.appendChild(pill);
            } else {
                td.textContent = value;
            }
            tr.append(td);
        });
        tbody.append(tr);
    });
    drawModelComparisonChart(models, bestModel);
}

function drawModelComparisonChart(models, bestModel) {
    const canvas = document.getElementById('modelComparisonChart');
    if (!canvas || models.length === 0) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const paddingLeft = Math.min(145, Math.max(100, width * 0.25));
    const paddingRight = 64;
    const paddingTop = 18;
    const paddingBottom = 26;
    const plotWidth = Math.max(60, width - paddingLeft - paddingRight);
    const plotHeight = height - paddingTop - paddingBottom;

    const scores = models.map((m) => Number(m[activeMetric]) || 0);
    const minData = Math.min(...scores);
    const maxData = Math.max(...scores);
    const axisMin = Math.max(0, Math.floor((minData - 0.06) * 20) / 20);
    const axisMax = Math.min(1, Math.ceil((maxData + 0.04) * 20) / 20);
    const span = Math.max(0.05, axisMax - axisMin);

    ctx.clearRect(0, 0, width, height);

    // Subtle vertical gridlines
    const ticks = 4;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748b';
    ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';

    for (let t = 0; t <= ticks; t++) {
        const ratio = t / ticks;
        const gx = paddingLeft + ratio * plotWidth;
        const tickVal = axisMin + ratio * span;
        ctx.beginPath();
        ctx.moveTo(gx, paddingTop);
        ctx.lineTo(gx, height - paddingBottom);
        ctx.stroke();
        const labelText = activeMetric === 'ROC-AUC' ? tickVal.toFixed(2) : `${(tickVal * 100).toFixed(0)}%`;
        ctx.fillText(labelText, gx, height - paddingBottom + 6);
    }

    const barHeight = Math.min(30, Math.max(18, (plotHeight / models.length) * 0.56));
    const stepY = plotHeight / models.length;
    barHitboxes = [];

    models.forEach((model, i) => {
        const score = Number(model[activeMetric]) || 0;
        const highlight = model.Model === bestModel;
        const y = paddingTop + i * stepY + (stepY - barHeight) / 2;
        const normalized = Math.max(0, Math.min(1, (score - axisMin) / span));
        const barWidth = Math.max(8, normalized * plotWidth);

        // Model Label
        ctx.fillStyle = highlight ? '#f8fafc' : '#94a3b8';
        ctx.font = highlight ? "600 12px 'Plus Jakarta Sans', sans-serif" : "500 11.5px 'Plus Jakarta Sans', sans-serif";
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        const displayName = model.Model.length > 20 ? model.Model.slice(0, 18) + '…' : model.Model;
        ctx.fillText(displayName, paddingLeft - 12, y + barHeight / 2);

        // Track
        ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
        ctx.beginPath();
        ctx.roundRect(paddingLeft, y, plotWidth, barHeight, 6);
        ctx.fill();

        // Fill
        if (highlight) {
            const grad = ctx.createLinearGradient(paddingLeft, 0, paddingLeft + barWidth, 0);
            grad.addColorStop(0, '#f43f5e');
            grad.addColorStop(1, '#a855f7');
            ctx.fillStyle = grad;
        } else {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.45)';
        }

        ctx.beginPath();
        ctx.roundRect(paddingLeft, y, barWidth, barHeight, 6);
        ctx.fill();

        const displayValue = activeMetric === 'ROC-AUC' ? score.toFixed(4) : `${(score * 100).toFixed(2)}%`;

        // Value Label
        ctx.fillStyle = highlight ? '#fda4af' : '#cbd5e1';
        ctx.font = "700 11.5px 'Outfit', sans-serif";
        ctx.textAlign = 'left';
        ctx.fillText(displayValue, Math.min(paddingLeft + barWidth + 8, width - paddingRight + 6), y + barHeight / 2);

        barHitboxes.push({
            x: paddingLeft,
            y,
            w: plotWidth,
            h: barHeight,
            label: model.Model,
            metric: activeMetric,
            displayValue
        });
    });
}

function drawBestModelProfileChart(info) {
    const canvas = document.getElementById('bestModelProfileChart');
    if (!canvas || !info || !info.metrics) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    ctx.clearRect(0, 0, width, height);

    const metricEntries = [
        { key: 'ROC-AUC', label: 'ROC-AUC', color: '#f43f5e' },
        { key: 'Accuracy', label: 'Accuracy', color: '#38bdf8' },
        { key: 'F1-Score', label: 'F1-Score', color: '#a855f7' },
        { key: 'Precision', label: 'Precision', color: '#10b981' },
        { key: 'Recall', label: 'Recall', color: '#f59e0b' }
    ];

    const padLeft = 40;
    const padRight = 18;
    const padTop = 22;
    const padBottom = 38;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    // Horizontal reference gridlines (0, 25, 50, 75, 100%)
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
    ctx.fillStyle = '#64748b';
    ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    [0, 0.25, 0.5, 0.75, 1.0].forEach((val) => {
        const y = padTop + (1 - val) * plotH;
        ctx.beginPath();
        ctx.moveTo(padLeft, y);
        ctx.lineTo(width - padRight, y);
        ctx.stroke();
        ctx.fillText(`${Math.round(val * 100)}%`, padLeft - 8, y);
    });

    const colW = plotW / metricEntries.length;
    const barW = Math.min(44, colW * 0.52);

    metricEntries.forEach((entry, idx) => {
        const val = Number(info.metrics[entry.key]);
        if (!Number.isFinite(val)) return;
        const clamped = Math.max(0, Math.min(1, val));
        const barH = clamped * plotH;
        const x = padLeft + idx * colW + (colW - barW) / 2;
        const y = padTop + plotH - barH;

        // Background track
        ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.beginPath();
        ctx.roundRect(x, padTop, barW, plotH, 8);
        ctx.fill();

        // Colored bar
        const grad = ctx.createLinearGradient(0, y, 0, padTop + plotH);
        grad.addColorStop(0, entry.color);
        grad.addColorStop(1, 'rgba(17, 22, 35, 0.7)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, 8);
        ctx.fill();

        // Value label
        ctx.fillStyle = '#f8fafc';
        ctx.font = "700 11.5px 'Outfit', sans-serif";
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${(val * 100).toFixed(1)}%`, x + barW / 2, y - 5);

        // X label
        ctx.fillStyle = '#94a3b8';
        ctx.font = "500 11px 'Plus Jakarta Sans', sans-serif";
        ctx.textBaseline = 'top';
        ctx.fillText(entry.label, x + barW / 2, padTop + plotH + 10);
    });
}

function escapeHtml(value) {
    const div = document.createElement('div');
    div.textContent = value;
    return div.innerHTML;
}
