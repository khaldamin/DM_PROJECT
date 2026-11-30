/**
 * Cupid AI — Model Performance Dashboard Visualizer
 * Renders Canvas-based charts and updates metrics dynamically.
 */

document.addEventListener('DOMContentLoaded', () => {
    loadBenchmarkDashboard();
});

async function loadBenchmarkDashboard() {
    const [infoResult, comparisonResult] = await Promise.allSettled([
        fetchBenchmarkApi('/api/model-info'),
        fetchBenchmarkApi('/api/model-comparison')
    ]);

    let bestModel = null;
    if (infoResult.status === 'fulfilled') {
        bestModel = infoResult.value.best_model;
        renderModelInfo(infoResult.value);
    } else {
        showModelInfoError(infoResult.reason);
    }

    if (comparisonResult.status === 'fulfilled') {
        renderComparison(comparisonResult.value.models || [], bestModel);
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
    document.querySelectorAll('.metric-val').forEach(element => {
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
        'ROC-AUC': 'val_roc_auc', Accuracy: 'val_accuracy',
        Precision: 'val_precision', Recall: 'val_recall', 'F1-Score': 'val_f1'
    };
    Object.entries(ids).forEach(([metric, id]) => {
        const element = document.getElementById(id);
        if (element && Number.isFinite(Number(metrics[metric]))) {
            element.textContent = percentKeys.includes(metric)
                ? `${(Number(metrics[metric]) * 100).toFixed(2)}%`
                : Number(metrics[metric]).toFixed(4);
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
            td.textContent = value;
            if (index === 0 && isBest) {
                const strong = document.createElement('strong');
                strong.textContent = `${value} (meilleur modèle)`;
                td.replaceChildren(strong);
            }
            tr.append(td);
        });
        tbody.append(tr);
    });
    drawModelComparisonChart(models, bestModel);
}

function drawModelComparisonChart(models, bestModel) {
    const canvas = document.getElementById('modelComparisonChart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const paddingLeft = 110;
    const paddingRight = 60;
    const barHeight = 28;
    const gap = (height - (models.length * barHeight)) / (models.length + 1);

    ctx.clearRect(0, 0, width, height);

    models.forEach((model, i) => {
        const m = { name: model.Model, score: Number(model['ROC-AUC']), highlight: model.Model === bestModel };
        const y = gap + i * (barHeight + gap);
        const maxScore = 0.85;
        const barWidth = ((m.score - 0.65) / (maxScore - 0.65)) * (width - paddingLeft - paddingRight);

        // Label
        ctx.fillStyle = m.highlight ? "#ffffff" : "rgba(255, 255, 255, 0.7)";
        ctx.font = m.highlight ? "bold 13px 'Plus Jakarta Sans', sans-serif" : "12px 'Plus Jakarta Sans', sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(m.name, paddingLeft - 12, y + barHeight / 2);

        // Bar background track
        ctx.fillStyle = "rgba(255, 255, 255, 0.05)";
        ctx.beginPath();
        ctx.roundRect(paddingLeft, y, width - paddingLeft - paddingRight, barHeight, 6);
        ctx.fill();

        // Bar fill
        if (m.highlight) {
            const grad = ctx.createLinearGradient(paddingLeft, 0, paddingLeft + barWidth, 0);
            grad.addColorStop(0, '#ff758c');
            grad.addColorStop(1, '#ff7eb3');
            ctx.fillStyle = grad;
        } else {
            ctx.fillStyle = "rgba(255, 255, 255, 0.25)";
        }

        ctx.beginPath();
        ctx.roundRect(paddingLeft, y, Math.max(10, barWidth), barHeight, 6);
        ctx.fill();

        // Score text
        ctx.fillStyle = m.highlight ? "#ff7eb3" : "#ffffff";
        ctx.font = "bold 12px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.score.toFixed(4), Math.min(paddingLeft + barWidth + 8, width - paddingRight + 8), y + barHeight / 2);
    });
}

function escapeHtml(value) {
    const div = document.createElement('div');
    div.textContent = value;
    return div.innerHTML;
}
