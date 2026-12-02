// Interactive JavaScript for Cupid AI Matchmaker

const DEFAULT_PROFILE_VALUES = {
    a_age: 28, a_education: 3, a_location: 'Urban', a_career_field: 'Tech', a_love_language: 'Quality Time',
    a_openness: 7.5, a_extraversion: 6.0, a_agreeableness: 8.0, a_conscientiousness: 7.0,
    a_career_ambition: 8.0, a_chronotype: 5.0, a_spontaneity: 6.5, a_emotional_expressiveness: 7.0,

    b_age: 27, b_education: 3, b_location: 'Urban', b_career_field: 'Healthcare', b_love_language: 'Quality Time',
    b_openness: 7.0, b_extraversion: 6.5, b_agreeableness: 8.5, b_conscientiousness: 7.5,
    b_career_ambition: 7.5, b_chronotype: 5.5, b_spontaneity: 6.0, b_emotional_expressiveness: 7.5
};

let pairComparisonChartInstance = null;

function updateVal(id) {
    const input = document.getElementById(id);
    const label = document.getElementById('val_' + id);
    if (label && input) {
        label.innerText = parseFloat(input.value).toFixed(1);
    }
    if (input && window.CupidUI) {
        window.CupidUI.updateSliderFill(input);
    }
}

function clearActivePreset() {
    document.querySelectorAll('.btn-preset[data-preset]').forEach((btn) => {
        btn.classList.remove('is-active');
        btn.setAttribute('aria-pressed', 'false');
    });
}

function applyProfileValues(values) {
    for (const key in values) {
        const el = document.getElementById(key);
        if (el) {
            el.value = values[key];
            if (el.type === 'range') {
                updateVal(key);
            }
        }
    }
    validateAgeInput('a_age');
    validateAgeInput('b_age');
}

// Preset Loader
function loadPreset(type) {
    const presets = {
        perfect: {
            a_age: 28, a_education: 3, a_location: 'Urban', a_career_field: 'Tech', a_love_language: 'Quality Time',
            a_openness: 8.0, a_extraversion: 7.0, a_agreeableness: 8.5, a_conscientiousness: 8.0,
            a_career_ambition: 8.0, a_chronotype: 6.0, a_spontaneity: 7.0, a_emotional_expressiveness: 8.0,

            b_age: 27, b_education: 3, b_location: 'Urban', b_career_field: 'Healthcare', b_love_language: 'Quality Time',
            b_openness: 8.0, b_extraversion: 7.5, b_agreeableness: 9.0, b_conscientiousness: 8.0,
            b_career_ambition: 7.5, b_chronotype: 6.0, b_spontaneity: 7.0, b_emotional_expressiveness: 8.5
        },
        balanced: {
            a_age: 30, a_education: 2, a_location: 'Suburban', a_career_field: 'Finance', a_love_language: 'Acts of Service',
            a_openness: 6.5, a_extraversion: 6.0, a_agreeableness: 7.5, a_conscientiousness: 7.5,
            a_career_ambition: 7.0, a_chronotype: 4.0, a_spontaneity: 5.5, a_emotional_expressiveness: 6.5,

            b_age: 31, b_education: 2, b_location: 'Suburban', b_career_field: 'Marketing', b_love_language: 'Acts of Service',
            b_openness: 7.0, b_extraversion: 6.5, b_agreeableness: 7.0, b_conscientiousness: 6.5,
            b_career_ambition: 6.5, b_chronotype: 5.0, b_spontaneity: 6.0, b_emotional_expressiveness: 7.0
        },
        opposites: {
            a_age: 26, a_education: 2, a_location: 'Urban', a_career_field: 'Creative Arts', a_love_language: 'Physical Touch',
            a_openness: 9.0, a_extraversion: 9.0, a_agreeableness: 6.5, a_conscientiousness: 4.5,
            a_career_ambition: 5.0, a_chronotype: 9.0, a_spontaneity: 9.5, a_emotional_expressiveness: 9.0,

            b_age: 32, b_education: 4, b_location: 'Suburban', b_career_field: 'Law', b_love_language: 'Words of Affirmation',
            b_openness: 5.0, b_extraversion: 3.5, b_agreeableness: 8.0, b_conscientiousness: 9.5,
            b_career_ambition: 9.0, b_chronotype: 2.0, b_spontaneity: 3.0, b_emotional_expressiveness: 5.0
        },
        clash: {
            a_age: 24, a_education: 1, a_location: 'Rural', a_career_field: 'Entrepreneurship', a_love_language: 'Receiving Gifts',
            a_openness: 3.0, a_extraversion: 2.0, a_agreeableness: 3.5, a_conscientiousness: 3.0,
            a_career_ambition: 9.5, a_chronotype: 1.0, a_spontaneity: 1.0, a_emotional_expressiveness: 2.0,

            b_age: 42, b_education: 4, b_location: 'Urban', b_career_field: 'Education', b_love_language: 'Quality Time',
            b_openness: 9.5, b_extraversion: 9.5, b_agreeableness: 9.0, b_conscientiousness: 9.0,
            b_career_ambition: 3.0, b_chronotype: 9.5, b_spontaneity: 9.5, b_emotional_expressiveness: 9.5
        }
    };

    const p = presets[type];
    if (!p) return;

    clearActivePreset();
    const activeBtn = document.querySelector(`.btn-preset[data-preset="${type}"]`);
    if (activeBtn) {
        activeBtn.classList.add('is-active');
        activeBtn.setAttribute('aria-pressed', 'true');
    }

    applyProfileValues(p);
}

function swapPartners() {
    const fields = [
        'age', 'education', 'location', 'career_field', 'love_language',
        'openness', 'extraversion', 'agreeableness', 'conscientiousness',
        'career_ambition', 'chronotype', 'spontaneity', 'emotional_expressiveness'
    ];
    fields.forEach((field) => {
        const elA = document.getElementById(`a_${field}`);
        const elB = document.getElementById(`b_${field}`);
        if (!elA || !elB) return;
        const temp = elA.value;
        elA.value = elB.value;
        elB.value = temp;
        if (elA.type === 'range') {
            updateVal(`a_${field}`);
            updateVal(`b_${field}`);
        }
    });
    clearActivePreset();
    validateAgeInput('a_age');
    validateAgeInput('b_age');
}

function resetProfiles() {
    clearActivePreset();
    applyProfileValues(DEFAULT_PROFILE_VALUES);
}

function validateAgeInput(id) {
    const input = document.getElementById(id);
    const err = document.getElementById(`err_${id}`);
    if (!input) return true;
    const val = Number(input.value);
    const isValid = Number.isInteger(val) && val >= 18 && val <= 55;
    input.classList.toggle('is-invalid', !isValid);
    if (err) {
        err.classList.toggle('visible', !isValid);
    }
    return isValid;
}

document.addEventListener('DOMContentLoaded', () => {
    ['a_age', 'b_age'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('input', () => validateAgeInput(id));
        }
    });
    document.querySelectorAll('#compatibilityForm input, #compatibilityForm select').forEach((el) => {
        el.addEventListener('change', clearActivePreset);
    });
});

// Predict Compatibility
async function predictCompatibility() {
    const btn = document.getElementById('btnPredict');
    const errorBox = document.getElementById('predictionError');
    const resultsSection = document.getElementById('resultsSection');

    const ageAValid = validateAgeInput('a_age');
    const ageBValid = validateAgeInput('b_age');
    if (!ageAValid || !ageBValid) {
        if (errorBox) {
            errorBox.textContent = 'Please enter whole ages between 18 and 55 for both partners.';
            errorBox.hidden = false;
        }
        return;
    }

    btn.disabled = true;
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin" aria-hidden="true"></i> Running Machine Learning Pipeline...`;
    if (errorBox) { errorBox.hidden = true; errorBox.textContent = ''; }
    if (resultsSection) resultsSection.style.display = 'none';

    const formData = {
        a_age: parseFloat(document.getElementById('a_age').value),
        a_education: parseInt(document.getElementById('a_education').value, 10),
        a_location: document.getElementById('a_location').value,
        a_career_field: document.getElementById('a_career_field').value,
        a_love_language: document.getElementById('a_love_language').value,
        a_openness: parseFloat(document.getElementById('a_openness').value),
        a_extraversion: parseFloat(document.getElementById('a_extraversion').value),
        a_agreeableness: parseFloat(document.getElementById('a_agreeableness').value),
        a_conscientiousness: parseFloat(document.getElementById('a_conscientiousness').value),
        a_career_ambition: parseFloat(document.getElementById('a_career_ambition').value),
        a_chronotype: parseFloat(document.getElementById('a_chronotype').value),
        a_spontaneity: parseFloat(document.getElementById('a_spontaneity').value),
        a_emotional_expressiveness: parseFloat(document.getElementById('a_emotional_expressiveness').value),

        b_age: parseFloat(document.getElementById('b_age').value),
        b_education: parseInt(document.getElementById('b_education').value, 10),
        b_location: document.getElementById('b_location').value,
        b_career_field: document.getElementById('b_career_field').value,
        b_love_language: document.getElementById('b_love_language').value,
        b_openness: parseFloat(document.getElementById('b_openness').value),
        b_extraversion: parseFloat(document.getElementById('b_extraversion').value),
        b_agreeableness: parseFloat(document.getElementById('b_agreeableness').value),
        b_conscientiousness: parseFloat(document.getElementById('b_conscientiousness').value),
        b_career_ambition: parseFloat(document.getElementById('b_career_ambition').value),
        b_chronotype: parseFloat(document.getElementById('b_chronotype').value),
        b_spontaneity: parseFloat(document.getElementById('b_spontaneity').value),
        b_emotional_expressiveness: parseFloat(document.getElementById('b_emotional_expressiveness').value)
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });

        const data = await response.json();
        if (!response.ok || data.success !== true) {
            throw new Error(data.error || `Prediction service returned HTTP ${response.status}.`);
        }
        displayResults(data, formData);
    } catch (err) {
        console.error("Prediction API failed:", err);
        if (errorBox) {
            errorBox.textContent = err.message || 'Prediction is unavailable. Please try again later.';
            errorBox.hidden = false;
        }
    } finally {
        btn.disabled = false;
        btn.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles" aria-hidden="true"></i> Calculate Compatibility &amp; Predict Match`;
    }
}

// Render Results UI
function displayResults(data, input) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.style.display = 'block';

    const score = data.compatibility_score;
    document.getElementById('scorePercent').innerText = `${score}%`;

    // Circular Gauge animation
    const circle = document.getElementById('gaugeProgress');
    const radius = 42;
    const circumference = 2 * Math.PI * radius; // ~264
    const offset = circumference - (score / 100) * circumference;
    circle.style.strokeDasharray = `${circumference}`;
    circle.style.strokeDashoffset = `${offset}`;

    // Badge and Color
    const badge = document.getElementById('compatibilityBadge');
    if (data.compatible === 1) {
        badge.className = 'status-badge compatible';
        badge.innerHTML = `<i class="fa-solid fa-heart" aria-hidden="true"></i> High Compatibility`;
        circle.style.stroke = '#10b981';
    } else {
        badge.className = 'status-badge incompatible';
        badge.innerHTML = `<i class="fa-solid fa-heart-crack" aria-hidden="true"></i> High Friction`;
        circle.style.stroke = '#ef4444';
    }

    const sourcePill = document.getElementById('predictionSourcePill');
    if (sourcePill && data.prediction_source) {
        sourcePill.innerHTML = `<i class="fa-solid fa-microchip" aria-hidden="true"></i> ${data.prediction_source === 'saved_ml_model' ? 'Saved ML Model' : data.prediction_source}`;
    }

    document.getElementById('predictedOutcome').innerText = data.compatible === 1 ? "Strong Long-Term Match" : "Challenging / Volatile Match";
    document.getElementById('predictedLongevity').innerText = `~${data.estimated_longevity_months} months (heuristic estimate)`;
    document.getElementById('harmonyIndex').innerText = `${data.big5_harmony_score}%`;

    const distEl = document.getElementById('personalityDistance');
    if (distEl && data.personality_distance !== undefined) {
        distEl.innerText = `${Number(data.personality_distance).toFixed(2)} Euclidean`;
    }

    // Archetype Synergy from API
    if (data.archetype_a && data.archetype_b && data.archetype_affinity) {
        const nameA = document.getElementById('archetypeAName');
        const descA = document.getElementById('archetypeADesc');
        const nameB = document.getElementById('archetypeBName');
        const descB = document.getElementById('archetypeBDesc');
        const affPct = document.getElementById('archetypeAffinityPct');
        const affLevel = document.getElementById('archetypeAffinityLevel');

        if (nameA) nameA.textContent = data.archetype_a.name || '--';
        if (descA) descA.textContent = data.archetype_a.description || '';
        if (nameB) nameB.textContent = data.archetype_b.name || '--';
        if (descB) descB.textContent = data.archetype_b.description || '';
        if (affPct) affPct.textContent = `${data.archetype_affinity.affinity_pct}%`;
        if (affLevel) affLevel.textContent = data.archetype_affinity.affinity_level || '--';
    }

    // Live Partner A vs Partner B Trait Overlay Radar
    renderPairComparisonChart(input);

    // Breakdown Bars
    const big5Pct = Math.max(10, Math.min(100, 100 - (data.avg_trait_diff * 15)));
    document.getElementById('big5Bar').style.width = `${big5Pct}%`;
    document.getElementById('big5Desc').innerText = `Big 5 discrepancy: ${data.avg_trait_diff.toFixed(2)} pts average delta across personality dimensions.`;

    const chronoDiff = Math.abs(input.a_chronotype - input.b_chronotype);
    const lifestylePct = Math.max(10, 100 - (chronoDiff * 10));
    document.getElementById('lifestyleBar').style.width = `${lifestylePct}%`;
    document.getElementById('lifestyleDesc').innerText = `Chronotype gap is ${chronoDiff} pts. ${chronoDiff > 3 ? 'Opposite sleep/wake schedules may require compromise.' : 'Great daily rhythm synchronization!'}`;

    const sameLove = input.a_love_language === input.b_love_language;
    const expressDiff = Math.abs(input.a_emotional_expressiveness - input.b_emotional_expressiveness);
    const commPct = Math.max(10, (sameLove ? 50 : 20) + (10 - expressDiff) * 5);
    document.getElementById('commBar').style.width = `${commPct}%`;
    document.getElementById('commDesc').innerText = `${sameLove ? 'Identical love language (' + input.a_love_language + ') boosting emotional bond!' : 'Different love languages (' + input.a_love_language + ' vs ' + input.b_love_language + ').'}`;

    // Render Live XAI SHAP Breakdown (Decision Drivers)
    const strengthsList = document.getElementById('xaiStrengthsList');
    const frictionsList = document.getElementById('xaiFrictionsList');
    if (strengthsList && frictionsList) {
        strengthsList.replaceChildren();
        frictionsList.replaceChildren();

        const xai = data.xai_breakdown || { strengths: [], frictions: [] };
        const xaiStatus = document.getElementById('xaiStatus');
        if (xaiStatus) {
            xaiStatus.innerHTML = data.xai_available
                ? '<i class="fa-solid fa-shield-halved" aria-hidden="true"></i> Explications calcul&eacute;es par SHAP'
                : '<i class="fa-solid fa-circle-info" aria-hidden="true"></i> Explications indisponibles';
        }

        if (xai.strengths && xai.strengths.length > 0) {
            xai.strengths.forEach(item => {
                strengthsList.appendChild(createXaiListItem(item, 'pos'));
            });
        } else {
            strengthsList.innerHTML = `<li class="xai-item"><span class="xai-item-detail">Explications SHAP indisponibles</span></li>`;
        }

        if (xai.frictions && xai.frictions.length > 0) {
            xai.frictions.forEach(item => {
                frictionsList.appendChild(createXaiListItem(item, 'neg'));
            });
        } else {
            frictionsList.innerHTML = `<li class="xai-item"><span class="xai-item-detail">Explications SHAP indisponibles</span></li>`;
        }
    }

    // AI Advice List
    const adviceList = document.getElementById('adviceList');
    adviceList.replaceChildren();
    const advice = [];

    if (sameLove) {
        advice.push(`You both share the same primary love language (${input.a_love_language}), which provides a solid emotional foundation for deep connection.`);
    } else {
        advice.push(`Partner A prefers '${input.a_love_language}' while Partner B values '${input.b_love_language}'. Be intentional about expressing affection in your partner's preferred style.`);
    }

    if (chronoDiff >= 4) {
        advice.push(`Chronotype misalignment detected (${input.a_chronotype} vs ${input.b_chronotype}). Plan quality time during overlapping waking hours to avoid friction.`);
    } else {
        advice.push(`Similar chronotypes mean your energy levels align nicely throughout the morning and evening.`);
    }

    if (Math.abs(input.a_extraversion - input.b_extraversion) >= 4) {
        advice.push(`Extraversion discrepancy: One partner is significantly more social. Respect each other's recharge time and social battery needs.`);
    }

    if (score >= 70) {
        advice.push(`High Machine Learning compatibility index! Your core values, temperament, and communication dynamics show exceptional long-term synergy.`);
    } else {
        advice.push(`The predictive model highlights personality differences. Open communication and active conflict resolution will be key to longevity.`);
    }

    advice.forEach(item => {
        const li = document.createElement('li');
        li.innerText = item;
        adviceList.appendChild(li);
    });

    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function createXaiListItem(item, variant) {
    const li = document.createElement('li');
    li.className = 'xai-item';

    const left = document.createElement('div');
    left.className = 'xai-item-left';

    const title = document.createElement('span');
    title.className = 'xai-item-title';
    title.textContent = item.factor;

    const detail = document.createElement('span');
    detail.className = 'xai-item-detail';
    detail.textContent = item.detail;

    left.append(title, detail);

    const badge = document.createElement('span');
    badge.className = `xai-impact-badge ${variant}`;
    badge.textContent = item.impact;

    li.append(left, badge);
    return li;
}

function renderPairComparisonChart(input) {
    const canvas = document.getElementById('pairComparisonChart');
    if (!canvas || typeof Chart === 'undefined') return;

    const labels = [
        'Openness',
        'Extraversion',
        'Agreeableness',
        'Conscientiousness',
        'Career Ambition',
        'Chronotype',
        'Spontaneity',
        'Expressiveness'
    ];

    const dataA = [
        input.a_openness, input.a_extraversion, input.a_agreeableness, input.a_conscientiousness,
        input.a_career_ambition, input.a_chronotype, input.a_spontaneity, input.a_emotional_expressiveness
    ];

    const dataB = [
        input.b_openness, input.b_extraversion, input.b_agreeableness, input.b_conscientiousness,
        input.b_career_ambition, input.b_chronotype, input.b_spontaneity, input.b_emotional_expressiveness
    ];

    if (pairComparisonChartInstance) {
        pairComparisonChartInstance.destroy();
    }

    pairComparisonChartInstance = new Chart(canvas, {
        type: 'radar',
        data: {
            labels,
            datasets: [
                {
                    label: 'Partner A',
                    data: dataA,
                    borderColor: '#f43f5e',
                    backgroundColor: 'rgba(244, 63, 94, 0.16)',
                    pointBackgroundColor: '#f43f5e',
                    borderWidth: 2,
                    pointRadius: 3
                },
                {
                    label: 'Partner B',
                    data: dataB,
                    borderColor: '#38bdf8',
                    backgroundColor: 'rgba(56, 189, 248, 0.16)',
                    pointBackgroundColor: '#38bdf8',
                    borderWidth: 2,
                    pointRadius: 3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#cbd5e1',
                        usePointStyle: true,
                        pointStyle: 'circle',
                        padding: 14,
                        font: { family: 'Plus Jakarta Sans', size: 12 }
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(9, 11, 16, 0.95)',
                    borderColor: 'rgba(255,255,255,0.15)',
                    borderWidth: 1,
                    padding: 10
                }
            },
            scales: {
                r: {
                    min: 0,
                    max: 10,
                    ticks: {
                        stepSize: 2,
                        color: '#64748b',
                        backdropColor: 'transparent',
                        font: { size: 10 }
                    },
                    pointLabels: {
                        color: '#cbd5e1',
                        font: { family: 'Outfit', size: 11, weight: '500' }
                    },
                    grid: { color: 'rgba(148, 163, 184, 0.16)' },
                    angleLines: { color: 'rgba(148, 163, 184, 0.16)' }
                }
            }
        }
    });
}
