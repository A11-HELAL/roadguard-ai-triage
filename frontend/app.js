"use strict";

const STEP_CONFIG = [
    {
        title: "Time & Location",
        fields: [
            { name: "Day_of_week", label: "Day of Week", type: "select" },
            { name: "Hour", label: "Hour of Day (0–23)", type: "range", min: 0, max: 23 },
            { name: "Area_accident_occured", label: "Area Where Accident Occurred", type: "select" },
        ],
    },
    {
        title: "Driver & Vehicle",
        fields: [
            { name: "Age_band_of_driver", label: "Driver Age Band", type: "select" },
            { name: "Sex_of_driver", label: "Driver Sex", type: "select" },
            { name: "Educational_level", label: "Driver Educational Level", type: "select" },
            { name: "Driving_experience", label: "Driving Experience", type: "select" },
            { name: "Vehicle_driver_relation", label: "Driver-Vehicle Relationship", type: "select" },
            { name: "Type_of_vehicle", label: "Vehicle Type", type: "select" },
            { name: "Owner_of_vehicle", label: "Vehicle Ownership", type: "select" },
        ],
    },
    {
        title: "Road & Weather",
        fields: [
            { name: "Lanes_or_Medians", label: "Lanes or Medians", type: "select" },
            { name: "Road_allignment", label: "Road Alignment", type: "select" },
            { name: "Types_of_Junction", label: "Junction Type", type: "select" },
            { name: "Road_surface_type", label: "Road Surface Type", type: "select" },
            { name: "Road_surface_conditions", label: "Road Surface Conditions", type: "select" },
            { name: "Light_conditions", label: "Light Conditions", type: "select" },
            { name: "Weather_conditions", label: "Weather Conditions", type: "select" },
        ],
    },
    {
        title: "Crash Details",
        fields: [
            { name: "Type_of_collision", label: "Type of Collision", type: "select" },
            { name: "Vehicle_movement", label: "Vehicle Movement", type: "select" },
            { name: "Pedestrian_movement", label: "Pedestrian Movement", type: "select" },
            { name: "Cause_of_accident", label: "Cause of Accident", type: "select" },
            { name: "Number_of_vehicles_involved", label: "Vehicles Involved", type: "range", min: 1, max: 20 },
            { name: "Number_of_casualties", label: "Number of Casualties", type: "range", min: 1, max: 20 },
        ],
    },
];

const SEVERITY_META = {
    0: {
        badge: "SLIGHT INJURY",
        title: "Low Severity — Standard Dispatch",
        guidance: "Predicted minor injury crash. Standard traffic response and routine medical check recommended.",
    },
    1: {
        badge: "SERIOUS INJURY",
        title: "Elevated Severity — Priority EMS Dispatch",
        guidance: "Predicted serious injury risk. Prioritize ambulance dispatch and trauma-ready emergency units.",
    },
    2: {
        badge: "FATAL INJURY",
        title: "Critical Severity — Immediate Trauma Alert",
        guidance: "High fatality risk profile. Trigger immediate multi-unit emergency, ALS trauma, and road clearance.",
    },
};

const PROB_BAR_ORDER = [
    { label: "Slight Injury", className: "bar-slight" },
    { label: "Serious Injury", className: "bar-serious" },
    { label: "Fatal Injury", className: "bar-fatal" },
];

const state = {
    view: "home",
    step: 0,
    options: null,
    demoPresets: null,
    formData: {},
    isSubmitting: false,
};

const dom = {};

function cacheDom() {
    const ids = [
        "brand-home-btn",
        "health-pill",
        "stats-pill",
        "error-banner",
        "error-message",
        "error-dismiss-btn",
        "view-home",
        "view-form",
        "view-result",
        "btn-start",
        "btn-demo-low",
        "btn-demo-high",
        "stat-macro-f1",
        "wizard-step-label",
        "wizard-step-pct",
        "wizard-progress-fill",
        "wizard-card-title",
        "wizard-fields",
        "triage-form",
        "btn-back",
        "btn-next",
        "btn-submit",
        "submit-spinner",
        "submit-label",
        "result-card",
        "result-badge",
        "result-meta",
        "result-title",
        "result-guidance",
        "prob-bars",
        "risk-factors",
        "submitted-inputs-body",
        "btn-new",
        "btn-home",
        "team-list",
    ];
    for (const id of ids) {
        dom[id] = document.getElementById(id);
    }
}

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = extractErrorMessage(data, `Request failed with HTTP ${response.status}`);
        throw new Error(detail);
    }
    return data;
}

function extractErrorMessage(payload, fallback) {
    if (!payload || !payload.detail) {
        return fallback;
    }
    if (typeof payload.detail === "string") {
        return payload.detail;
    }
    if (Array.isArray(payload.detail) && payload.detail.length > 0) {
        return payload.detail
            .map((err) => `${(err.loc || []).slice(-1)[0] || "field"}: ${err.msg}`)
            .join("; ");
    }
    return fallback;
}

function showError(message) {
    dom["error-message"].textContent = message;
    dom["error-banner"].classList.remove("hidden");
}

function clearError() {
    dom["error-banner"].classList.add("hidden");
    dom["error-message"].textContent = "";
}

function buildDefaultFormData(options) {
    const defaults = {
        Hour: 14,
        Number_of_vehicles_involved: 2,
        Number_of_casualties: 1,
    };
    for (const [field, choices] of Object.entries(options)) {
        if (Array.isArray(choices) && choices.length > 0) {
            defaults[field] = choices[0];
        }
    }
    return defaults;
}

function setView(viewName) {
    state.view = viewName;
    dom["view-home"].classList.toggle("hidden", viewName !== "home");
    dom["view-form"].classList.toggle("hidden", viewName !== "form");
    dom["view-result"].classList.toggle("hidden", viewName !== "result");
    window.scrollTo({ top: 0, behavior: "smooth" });
}

function renderTeam(members) {
    dom["team-list"].replaceChildren();
    for (const name of members) {
        const li = document.createElement("li");
        li.textContent = name;
        dom["team-list"].appendChild(li);
    }
}

function updateStatsDisplay(stats) {
    dom["stats-pill"].textContent = `Predictions: ${stats.total_predictions}`;
    if (typeof stats.test_macro_f1 === "number") {
        dom["stat-macro-f1"].textContent = stats.test_macro_f1.toFixed(4);
    }
}

async function refreshStats() {
    try {
        const stats = await fetchJson("/api/v1/stats");
        updateStatsDisplay(stats);
    } catch {
        dom["stats-pill"].textContent = "Predictions: —";
    }
}

function formatSliderValue(fieldDef, value) {
    if (fieldDef.name === "Hour") {
        return `${String(value).padStart(2, "0")}:00`;
    }
    return String(value);
}

function createSelectField(fieldDef) {
    const wrapper = document.createElement("div");
    wrapper.className = "field-group";

    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = `input-${fieldDef.name}`;
    label.textContent = fieldDef.label;

    const select = document.createElement("select");
    select.id = `input-${fieldDef.name}`;
    select.className = "select-input";

    const choices = (state.options && state.options[fieldDef.name]) || [];
    for (const choice of choices) {
        const option = document.createElement("option");
        option.value = choice;
        option.textContent = choice;
        select.appendChild(option);
    }

    const current = state.formData[fieldDef.name];
    if (current !== undefined && choices.includes(current)) {
        select.value = current;
    } else if (choices.length > 0) {
        state.formData[fieldDef.name] = choices[0];
        select.value = choices[0];
    }

    select.addEventListener("change", (event) => {
        state.formData[fieldDef.name] = event.target.value;
    });

    wrapper.append(label, select);
    return wrapper;
}

function createRangeField(fieldDef) {
    const wrapper = document.createElement("div");
    wrapper.className = "field-group";

    const labelRow = document.createElement("div");
    labelRow.className = "field-label-row";

    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = `input-${fieldDef.name}`;
    label.textContent = fieldDef.label;

    const initialValue = Number(state.formData[fieldDef.name] ?? fieldDef.min);
    state.formData[fieldDef.name] = initialValue;

    const badge = document.createElement("span");
    badge.className = "slider-value";
    badge.textContent = formatSliderValue(fieldDef, initialValue);

    const input = document.createElement("input");
    input.id = `input-${fieldDef.name}`;
    input.type = "range";
    input.className = "range-input";
    input.min = String(fieldDef.min);
    input.max = String(fieldDef.max);
    input.value = String(initialValue);

    input.addEventListener("input", (event) => {
        const numericVal = Number(event.target.value);
        state.formData[fieldDef.name] = numericVal;
        badge.textContent = formatSliderValue(fieldDef, numericVal);
    });

    labelRow.append(label, badge);
    wrapper.append(labelRow, input);
    return wrapper;
}

function renderWizardStep() {
    const stepConfig = STEP_CONFIG[state.step];
    const stepNumber = state.step + 1;
    const totalSteps = STEP_CONFIG.length;
    const pct = stepNumber * 25;

    dom["wizard-step-label"].textContent = `Step ${stepNumber} of ${totalSteps} — ${stepConfig.title}`;
    dom["wizard-step-pct"].textContent = `${pct}%`;
    dom["wizard-progress-fill"].style.width = `${pct}%`;
    dom["wizard-card-title"].textContent = stepConfig.title;

    const fieldNodes = stepConfig.fields.map((fieldDef) =>
        fieldDef.type === "range" ? createRangeField(fieldDef) : createSelectField(fieldDef)
    );
    dom["wizard-fields"].replaceChildren(...fieldNodes);

    dom["btn-back"].disabled = state.step === 0 || state.isSubmitting;
    dom["btn-next"].classList.toggle("hidden", state.step === totalSteps - 1);
    dom["btn-submit"].classList.toggle("hidden", state.step !== totalSteps - 1);
}

function setSubmitting(active) {
    state.isSubmitting = active;
    dom["btn-submit"].disabled = active;
    dom["btn-back"].disabled = active || state.step === 0;
    dom["btn-demo-low"].disabled = active || !state.demoPresets;
    dom["btn-demo-high"].disabled = active || !state.demoPresets;
    dom["submit-spinner"].classList.toggle("hidden", !active);
    dom["submit-label"].textContent = active ? "Scoring…" : "Predict Severity →";
}

function renderProbabilityBars(probabilities) {
    dom["prob-bars"].replaceChildren();
    const fillsToAnimate = [];

    for (const item of PROB_BAR_ORDER) {
        const rawProb = Number(probabilities[item.label] ?? 0);
        const pct = Math.max(0, Math.min(100, rawProb * 100));

        const row = document.createElement("div");
        const header = document.createElement("div");
        header.className = "prob-header";

        const nameSpan = document.createElement("span");
        nameSpan.textContent = item.label;

        const pctSpan = document.createElement("span");
        pctSpan.textContent = `${pct.toFixed(1)}%`;

        const track = document.createElement("div");
        track.className = "bar-track";

        const fill = document.createElement("div");
        fill.className = `bar-fill ${item.className}`;
        fill.style.width = "0%";
        fillsToAnimate.push({ fill, targetWidth: `${pct.toFixed(1)}%` });

        header.append(nameSpan, pctSpan);
        track.appendChild(fill);
        row.append(header, track);
        dom["prob-bars"].appendChild(row);
    }

    requestAnimationFrame(() => {
        for (const item of fillsToAnimate) {
            item.fill.style.width = item.targetWidth;
        }
    });
}

function renderRiskFactors(riskFactors) {
    dom["risk-factors"].replaceChildren();
    for (const factor of riskFactors) {
        const chip = document.createElement("div");
        chip.className = "risk-chip";

        const featureEl = document.createElement("span");
        featureEl.className = "risk-name";
        featureEl.textContent = factor.feature.replaceAll("_", " ");

        const valueEl = document.createElement("span");
        valueEl.className = "risk-val";
        valueEl.textContent = String(factor.value);

        const weightEl = document.createElement("span");
        weightEl.className = "risk-weight";
        weightEl.textContent = `${(Number(factor.importance) * 100).toFixed(1)}%`;

        chip.append(featureEl, valueEl, weightEl);
        dom["risk-factors"].appendChild(chip);
    }
}

function renderSubmittedInputs(payload) {
    dom["submitted-inputs-body"].replaceChildren();
    for (const [key, val] of Object.entries(payload)) {
        const tr = document.createElement("tr");
        const th = document.createElement("th");
        th.scope = "row";
        th.textContent = key;

        const td = document.createElement("td");
        td.textContent = String(val);

        tr.append(th, td);
        dom["submitted-inputs-body"].appendChild(tr);
    }
}

function renderResult(prediction, submittedPayload) {
    const severityClass = SEVERITY_META[prediction.predicted_class] ? prediction.predicted_class : 0;
    const meta = SEVERITY_META[severityClass];
    dom["result-card"].className = `result-card severity-${severityClass}`;
    dom["result-badge"].textContent = meta.badge;
    dom["result-meta"].textContent = `${prediction.latency_ms.toFixed(2)} ms · v${prediction.model_version}`;
    dom["result-title"].textContent = meta.title;
    dom["result-guidance"].textContent = meta.guidance;

    renderProbabilityBars(prediction.probabilities);
    renderRiskFactors(prediction.risk_factors || []);
    renderSubmittedInputs(submittedPayload);
    setView("result");
}

async function submitPrediction(payload) {
    if (state.isSubmitting) {
        return;
    }
    clearError();
    setSubmitting(true);
    try {
        const prediction = await fetchJson("/api/v1/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        state.formData = { ...payload };
        renderResult(prediction, payload);
        await refreshStats();
    } catch (error) {
        showError(`Prediction failed: ${error.message}`);
    } finally {
        setSubmitting(false);
    }
}

function startNewAssessment() {
    clearError();
    if (!state.options) {
        showError("Options are still loading or unavailable from the API.");
        return;
    }
    state.formData = buildDefaultFormData(state.options);
    state.step = 0;
    renderWizardStep();
    setView("form");
}

function bindEvents() {
    dom["error-dismiss-btn"].addEventListener("click", clearError);
    dom["brand-home-btn"].addEventListener("click", () => setView("home"));
    dom["btn-home"].addEventListener("click", () => setView("home"));
    dom["btn-start"].addEventListener("click", startNewAssessment);
    dom["btn-new"].addEventListener("click", startNewAssessment);

    dom["btn-demo-low"].addEventListener("click", () => {
        if (state.demoPresets && state.demoPresets.low_risk) {
            submitPrediction({ ...state.demoPresets.low_risk });
        }
    });

    dom["btn-demo-high"].addEventListener("click", () => {
        if (state.demoPresets && state.demoPresets.high_risk) {
            submitPrediction({ ...state.demoPresets.high_risk });
        }
    });

    dom["btn-back"].addEventListener("click", () => {
        if (state.step > 0) {
            state.step -= 1;
            renderWizardStep();
        }
    });

    dom["btn-next"].addEventListener("click", () => {
        if (state.step < STEP_CONFIG.length - 1) {
            state.step += 1;
            renderWizardStep();
        }
    });

    dom["triage-form"].addEventListener("submit", (event) => {
        event.preventDefault();
        if (state.step < STEP_CONFIG.length - 1) {
            state.step += 1;
            renderWizardStep();
            return;
        }
        submitPrediction({ ...state.formData });
    });
}

async function initApp() {
    cacheDom();
    bindEvents();

    const [healthRes, optionsRes, statsRes] = await Promise.allSettled([
        fetchJson("/health"),
        fetchJson("/api/v1/options"),
        fetchJson("/api/v1/stats"),
    ]);

    if (healthRes.status === "fulfilled" && healthRes.value.model_loaded) {
        dom["health-pill"].textContent = `API OK · ${healthRes.value.model_name}`;
        dom["health-pill"].classList.add("pill-ok");
    } else {
        dom["health-pill"].textContent = "API Degraded";
        dom["health-pill"].classList.add("pill-error");
    }

    if (optionsRes.status === "fulfilled") {
        state.options = optionsRes.value.options;
        state.demoPresets = optionsRes.value.demo_presets;
        state.formData = buildDefaultFormData(state.options);
        renderTeam(optionsRes.value.team_members || []);
        dom["btn-demo-low"].disabled = false;
        dom["btn-demo-high"].disabled = false;
    } else {
        dom["btn-start"].disabled = true;
        showError(`Unable to load API metadata: ${optionsRes.reason.message}`);
    }

    if (statsRes.status === "fulfilled") {
        updateStatsDisplay(statsRes.value);
    } else {
        dom["stats-pill"].textContent = "Predictions: —";
    }
}

document.addEventListener("DOMContentLoaded", initApp);
