/**
 * Cupid AI — Archetype Explorer, Clustering Stats & Diagnostic Quiz Logic
 */

const ARCHETYPE_CENTROIDS = [
    { id: 0, name: "The Grounded Stabilizers", desc: "Reliable, structured, and empathetic. High Agreeableness and Conscientiousness.", agree: 0.68, con: 0.45, extra: 0.40 },
    { id: 1, name: "The Dynamic Visionaries", desc: "Ambitious, outgoing, and career-driven. High Extraversion and Conscientiousness.", agree: 0.60, con: 0.65, extra: 0.65 },
    { id: 2, name: "The Spontaneous Socializers", desc: "High spontaneity, present-focused, lively emotional style, and flexible planning.", agree: 0.29, con: 0.56, extra: 0.35 },
    { id: 3, name: "The Independent Thinkers", desc: "Introspective, analytical, and calm. High cognitive depth and quiet focus.", agree: 0.45, con: 0.31, extra: 0.61 }
];

document.addEventListener('DOMContentLoaded', () => {
    loadClusteringStats();
});

async function loadClusteringStats() {
    const tbody = document.getElementById('clusteringStatsRows');
    if (!tbody) return;

    try {
        const res = await fetch('/api/clustering-stats');
        const data = await res.json();
        if (!res.ok || data.success === false) {
            throw new Error(data.error || 'Clustering metrics unavailable.');
        }
        const rows = data.clustering_algorithms || [];
        tbody.replaceChildren();
        if (rows.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5">No clustering records found.</td></tr>';
            return;
        }
        rows.forEach((alg, idx) => {
            const tr = document.createElement('tr');
            if (idx === 0) tr.className = 'best';

            const nameTd = document.createElement('td');
            const strong = document.createElement('strong');
            strong.textContent = alg.Algorithm || 'Unknown';
            nameTd.appendChild(strong);

            const nTd = document.createElement('td');
            nTd.textContent = alg.N_Clusters ?? '—';

            const silTd = document.createElement('td');
            silTd.textContent = alg.Silhouette_Score !== undefined && alg.Silhouette_Score !== null && !Number.isNaN(Number(alg.Silhouette_Score))
                ? Number(alg.Silhouette_Score).toFixed(4)
                : (alg.Noise_Ratio !== undefined ? `Noise: ${(Number(alg.Noise_Ratio) * 100).toFixed(2)}%` : '—');

            const dbTd = document.createElement('td');
            dbTd.textContent = alg.Davies_Bouldin_Index !== undefined && alg.Davies_Bouldin_Index !== null && !Number.isNaN(Number(alg.Davies_Bouldin_Index))
                ? Number(alg.Davies_Bouldin_Index).toFixed(4)
                : '—';

            const chTd = document.createElement('td');
            chTd.textContent = alg.Calinski_Harabasz_Score !== undefined && alg.Calinski_Harabasz_Score !== null && !Number.isNaN(Number(alg.Calinski_Harabasz_Score))
                ? Number(alg.Calinski_Harabasz_Score).toFixed(2)
                : '—';

            tr.append(nameTd, nTd, silTd, dbTd, chTd);
            tbody.appendChild(tr);
        });
    } catch (err) {
        tbody.innerHTML = `<tr><td colspan="5" role="alert">Unable to load clustering benchmarks: ${err.message}</td></tr>`;
    }
}

function diagnoseArchetype() {
    const agree = parseFloat(document.getElementById('quiz_agree').value) / 10.0;
    const con = parseFloat(document.getElementById('quiz_con').value) / 10.0;
    const extra = parseFloat(document.getElementById('quiz_extra').value) / 10.0;

    let minDistance = Infinity;
    let closestArch = null;

    const scored = ARCHETYPE_CENTROIDS.map(arch => {
        const dist = Math.sqrt(
            Math.pow(arch.agree - agree, 2) +
            Math.pow(arch.con - con, 2) +
            Math.pow(arch.extra - extra, 2)
        );
        const proximity = 1 / (1 + dist);
        if (dist < minDistance) {
            minDistance = dist;
            closestArch = arch;
        }
        return { arch, dist, proximity };
    });

    const placeholder = document.getElementById('quizPlaceholder');
    const resultBox = document.getElementById('quizResult');
    const nameEl = document.getElementById('quizArchName');
    const descEl = document.getElementById('quizArchDesc');
    const listEl = document.getElementById('quizProximityList');

    if (closestArch && resultBox) {
        if (placeholder) placeholder.style.display = 'none';
        nameEl.innerText = `${closestArch.id}. ${closestArch.name}`;
        descEl.innerText = `${closestArch.desc} (Proximity Score: ${(1 / (1 + minDistance)).toFixed(2)})`;
        resultBox.style.display = 'block';

        if (listEl) {
            listEl.replaceChildren();
            scored
                .sort((a, b) => b.proximity - a.proximity)
                .forEach(({ arch, proximity }) => {
                    const row = document.createElement('div');
                    row.className = 'quiz-prox-row';
                    const pct = Math.round(proximity * 100);

                    const label = document.createElement('span');
                    label.textContent = `${arch.id}. ${arch.name}`;

                    const val = document.createElement('strong');
                    val.className = 'tabular-nums';
                    val.textContent = `${proximity.toFixed(2)}`;

                    const track = document.createElement('div');
                    track.className = 'quiz-prox-track';
                    const fill = document.createElement('div');
                    fill.className = 'quiz-prox-fill';
                    fill.style.width = `${pct}%`;
                    track.appendChild(fill);

                    row.append(label, val, track);
                    listEl.appendChild(row);
                });
        }
    }
}
