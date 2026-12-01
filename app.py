"""RoadGuard AI — Light-mode Streamlit application for road accident severity triage."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_LABELS,
    prepare_single_input,
    prepare_training_data,
)

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "RTA_Dataset.csv"
MODEL_PATH = APP_DIR / "models" / "roadguard_pipeline.joblib"
UI_OPTIONS_PATH = APP_DIR / "models" / "ui_options.json"
STYLES_PATH = APP_DIR / "styles.css"

TEAM_MEMBERS: tuple[str, ...] = (
    "Ahmed Saad Helal",
    "Mohamed Abo El-Hagag",
    "Sherif Abdel-Moaty",
    "Mostafa Mahmoud",
    "Sameh Essam",
    "Hassan Abdel-Magid",
)

SEVERITY_META: dict[int, dict[str, str]] = {
    0: {
        "badge": "SLIGHT INJURY",
        "title": "Low Severity — Standard Dispatch",
        "summary": "Predicted minor injury crash. Standard traffic response and routine medical check recommended.",
        "color": "#10B981",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
    },
    1: {
        "badge": "SERIOUS INJURY",
        "title": "Elevated Severity — Priority EMS Dispatch",
        "summary": "Predicted serious injury risk. Prioritize ambulance dispatch and trauma-ready emergency units.",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
    },
    2: {
        "badge": "FATAL INJURY",
        "title": "Critical Severity — Immediate Trauma Alert",
        "summary": "High fatality risk profile. Trigger immediate multi-unit emergency, ALS trauma, and road-clearance response.",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
    },
}

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "low_risk": {
        "Day_of_week": "Wednesday",
        "Hour": 10,
        "Sex_of_driver": "Male",
        "Educational_level": "High school",
        "Vehicle_driver_relation": "Employee",
        "Driving_experience": "5-10yr",
        "Age_band_of_driver": "31-50",
        "Type_of_vehicle": "Automobile",
        "Owner_of_vehicle": "Owner",
        "Area_accident_occured": "Office areas",
        "Lanes_or_Medians": "Double carriageway (median)",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Dry",
        "Light_conditions": "Daylight",
        "Weather_conditions": "Normal",
        "Type_of_collision": "Collision with roadside-parked vehicles",
        "Number_of_vehicles_involved": 2,
        "Number_of_casualties": 1,
        "Vehicle_movement": "Going straight",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "No distancing",
    },
    "high_risk": {
        "Day_of_week": "Sunday",
        "Hour": 23,
        "Sex_of_driver": "Male",
        "Educational_level": "Elementary school",
        "Vehicle_driver_relation": "Employee",
        "Driving_experience": "1-2yr",
        "Age_band_of_driver": "18-30",
        "Type_of_vehicle": "Public (13-45 seats)",
        "Owner_of_vehicle": "Owner",
        "Area_accident_occured": "Outside rural areas",
        "Lanes_or_Medians": "Undivided Two way",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Wet or damp",
        "Light_conditions": "Darkness - no lighting",
        "Weather_conditions": "Raining",
        "Type_of_collision": "Rollover",
        "Number_of_vehicles_involved": 2,
        "Number_of_casualties": 4,
        "Vehicle_movement": "Turnover",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "Overspeed",
    },
}

STEP_DEFINITIONS: dict[int, tuple[str, list[tuple[str, str]]]] = {
    1: (
        "Time & Location",
        [
            ("Day_of_week", "Day of Week"),
            ("Area_accident_occured", "Area Where Accident Occurred"),
        ],
    ),
    2: (
        "Driver & Vehicle",
        [
            ("Age_band_of_driver", "Driver Age Band"),
            ("Sex_of_driver", "Driver Sex"),
            ("Educational_level", "Driver Educational Level"),
            ("Driving_experience", "Driving Experience"),
            ("Vehicle_driver_relation", "Driver-Vehicle Relationship"),
            ("Type_of_vehicle", "Vehicle Type"),
            ("Owner_of_vehicle", "Vehicle Ownership"),
        ],
    ),
    3: (
        "Road & Weather",
        [
            ("Lanes_or_Medians", "Lanes or Medians"),
            ("Road_allignment", "Road Alignment"),
            ("Types_of_Junction", "Junction Type"),
            ("Road_surface_type", "Road Surface Type"),
            ("Road_surface_conditions", "Road Surface Conditions"),
            ("Light_conditions", "Light Conditions"),
            ("Weather_conditions", "Weather Conditions"),
        ],
    ),
    4: (
        "Crash Details",
        [
            ("Type_of_collision", "Type of Collision"),
            ("Vehicle_movement", "Vehicle Movement"),
            ("Pedestrian_movement", "Pedestrian Movement"),
            ("Cause_of_accident", "Cause of Accident"),
        ],
    ),
}


STEP_SLIDERS: dict[int, list[tuple[str, str, int, int]]] = {
    1: [("Hour", "Hour of Day (0–23)", 0, 23)],
    4: [
        ("Number_of_vehicles_involved", "Vehicles Involved", 1, 7),
        ("Number_of_casualties", "Number of Casualties", 1, 8),
    ],
}


def _build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    min_frequency=0.02,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _train_bundle() -> dict[str, Any]:
    raw_df = pd.read_csv(DATA_PATH)
    X, y = prepare_training_data(raw_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline = Pipeline(
        [
            ("preprocessor", _build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=18,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    return {
        "model_name": "Random Forest",
        "pipeline": pipeline,
        "test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "target_labels": TARGET_LABELS,
    }


@st.cache_resource(show_spinner="Loading RoadGuard AI triage model...")
def load_bundle() -> dict[str, Any]:
    """Load local joblib bundle if present, otherwise train the champion pipeline."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return _train_bundle()


@st.cache_data
def load_ui_options() -> dict[str, list[str]]:
    """Load frequency-sorted clean dropdown choices exported from training data."""
    return json.loads(UI_OPTIONS_PATH.read_text(encoding="utf-8"))


def init_defaults(ui_options: dict[str, list[str]]) -> dict[str, Any]:
    """Build safe default values covering every input required by prepare_single_input."""
    defaults: dict[str, Any] = {
        field: options[0] for field, options in ui_options.items() if options
    }
    defaults.update(
        {
            "Hour": 14,
            "Number_of_vehicles_involved": 2,
            "Number_of_casualties": 1,
        }
    )
    return defaults


def _clear_widget_keys() -> None:
    for key in [k for k in st.session_state if k.startswith("widget_")]:
        del st.session_state[key]


def _set_assessment_data(payload: dict[str, Any], target_page: str, step: int = 1) -> None:
    st.session_state.data = dict(payload)
    st.session_state.page = target_page
    st.session_state.step = step
    _clear_widget_keys()


def _init_session_state(ui_options: dict[str, list[str]]) -> None:
    if "page" not in st.session_state:
        st.session_state.page = "home"
    if "step" not in st.session_state:
        st.session_state.step = 1
    if "data" not in st.session_state:
        st.session_state.data = init_defaults(ui_options)


def _render_select(field: str, label: str, ui_options: dict[str, list[str]]) -> None:
    options = ui_options[field]
    current = st.session_state.data.get(field, options[0])
    index = options.index(current) if current in options else 0
    st.session_state.data[field] = st.selectbox(
        label,
        options=options,
        index=index,
        key=f"widget_{field}",
    )


def _render_slider(field: str, label: str, min_val: int, max_val: int) -> None:
    current = int(st.session_state.data.get(field, min_val))
    clamped = max(min_val, min(max_val, current))
    st.session_state.data[field] = st.slider(
        label,
        min_value=min_val,
        max_value=max_val,
        value=clamped,
        key=f"widget_{field}",
    )


def render_sidebar(bundle: dict[str, Any]) -> None:
    """Render sidebar model status, demo presets, team roster, and home button."""
    with st.sidebar:
        st.title("🚦 RoadGuard AI")
        model_name = html.escape(str(bundle["model_name"]))
        macro_f1 = float(bundle["test_macro_f1"])
        accuracy = float(bundle["test_accuracy"])

        st.markdown(
            f"""
            <div class="sidebar-status-card">
                <div><strong>Active Model:</strong> {model_name}</div>
                <div><strong>Test Macro F1:</strong> {macro_f1:.4f}</div>
                <div><strong>Test Accuracy:</strong> {accuracy:.2%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Quick Demo Cases**")
        if st.button("🟢 Low-Risk Urban Crash", key="demo_low_btn"):
            _set_assessment_data(DEMO_PRESETS["low_risk"], target_page="result")
            st.rerun()

        if st.button("🔴 High-Risk Night Rollover", key="demo_high_btn"):
            _set_assessment_data(DEMO_PRESETS["high_risk"], target_page="result")
            st.rerun()

        st.divider()
        st.markdown("**Project Team**")
        team_items = "".join(f"<li>{html.escape(member)}</li>" for member in TEAM_MEMBERS)
        st.markdown(f'<ul class="team-list">{team_items}</ul>', unsafe_allow_html=True)

        if st.button("Back to Home", key="sidebar_home_btn"):
            st.session_state.page = "home"
            st.session_state.step = 1
            st.rerun()


def render_home_page(ui_options: dict[str, list[str]]) -> None:
    """Render the landing overview with CTA, dataset stats, and 3-step guide."""
    st.markdown(
        """
        <div class="hero-badge">Post-Crash Emergency Severity Triage</div>
        <h1 class="hero-title">Road Accident Severity Triage</h1>
        <p class="hero-subtitle">
            Estimate crash injury severity directly from scene, driver, vehicle, and environmental
            reports to support rapid emergency dispatch prioritization.
        </p>
        """,
        unsafe_allow_html=True,
    )

    cta_col, _ = st.columns([1.2, 1.8])
    with cta_col:
        if st.button("Start Severity Assessment →", type="primary", key="start_cta_btn"):
            _set_assessment_data(init_defaults(ui_options), target_page="form", step=1)
            st.rerun()

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    stat_cols = st.columns(3)
    stats = [
        ("12,316", "Accident Records", "Cleaned RTA crash reports"),
        ("2 Models", "RF vs. XGBoost", "5-fold stratified CV benchmark"),
        ("3 Tiers", "Slight · Serious · Fatal", "Class-balanced severity triage"),
    ]
    for col, (value, label, desc) in zip(stat_cols, stats):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-value">{value}</div>
                    <div class="stat-label">{label}</div>
                    <div class="stat-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)

    how_cols = st.columns(3)
    steps = [
        ("1", "Enter Crash Context", "Provide time, driver, vehicle, road, and collision conditions in 4 short steps."),
        ("2", "Stateless Preprocessing", "Clean inputs and engineer temporal and ordinal features identically to training."),
        ("3", "Instant Triage Output", "Inspect predicted severity tier and class probabilities for dispatch decisions."),
    ]
    for col, (num, title, desc) in zip(how_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="rg-card" style="height: 100%;">
                    <div class="step-num">{num}</div>
                    <div class="stat-label">{title}</div>
                    <div class="muted-text">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_step_inputs(step: int, ui_options: dict[str, list[str]]) -> None:
    _, select_fields = STEP_DEFINITIONS[step]
    col1, col2 = st.columns(2)
    for idx, (field, label) in enumerate(select_fields):
        with col1 if idx % 2 == 0 else col2:
            _render_select(field, label, ui_options)

    sliders = STEP_SLIDERS.get(step, [])
    if sliders:
        scol1, scol2 = st.columns(2)
        for idx, (field, label, min_val, max_val) in enumerate(sliders):
            with scol1 if idx % 2 == 0 else scol2:
                _render_slider(field, label, min_val, max_val)


def render_form_page(ui_options: dict[str, list[str]]) -> None:
    """Render the 4-step guided crash report wizard."""
    step = int(st.session_state.step)
    step_title, _ = STEP_DEFINITIONS[step]
    pct = step * 25

    st.markdown(
        f"""
        <div class="progress-header">
            <span>Step {step} of 4 — {step_title}</span>
            <span>{pct}%</span>
        </div>
        <div class="progress-track">
            <div class="progress-fill" style="width: {pct}%;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown(f'<div class="section-title">{step_title}</div>', unsafe_allow_html=True)
        _render_step_inputs(step, ui_options)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    back_col, _, next_col = st.columns([1, 1.4, 1])

    with back_col:
        if st.button("← Back", disabled=(step == 1), key=f"wizard_back_{step}"):
            st.session_state.step = step - 1
            st.rerun()

    with next_col:
        if step < 4:
            if st.button("Next →", type="primary", key=f"wizard_next_{step}"):
                st.session_state.step = step + 1
                st.rerun()
        else:
            if st.button("Predict Severity →", type="primary", key="wizard_submit"):
                st.session_state.page = "result"
                st.rerun()


def render_result_page(bundle: dict[str, Any], ui_options: dict[str, list[str]]) -> None:
    """Run inference on session inputs and display severity tier and probabilities."""
    features = prepare_single_input(st.session_state.data)
    pipeline = bundle["pipeline"]
    pred_class = int(pipeline.predict(features)[0])
    probs = pipeline.predict_proba(features)[0]
    target_labels: dict[int, str] = bundle["target_labels"]

    meta = SEVERITY_META[pred_class]
    st.markdown(
        f"""
        <div class="result-card" style="background-color: {meta['bg']}; border-color: {meta['border']};">
            <div class="result-badge" style="background-color: #FFFFFF; color: {meta['color']}; border: 1px solid {meta['border']};">
                {meta['badge']}
            </div>
            <h2 class="result-heading" style="color: {meta['color']};">{meta['title']}</h2>
            <p class="result-summary">{meta['summary']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_rows = []
    for class_idx in sorted(target_labels):
        label = html.escape(str(target_labels[class_idx]))
        prob_pct = float(probs[class_idx]) * 100
        bar_color = SEVERITY_META[class_idx]["color"]
        prob_rows.append(
            f"""
            <div class="prob-row">
                <div class="prob-meta">
                    <span>{label}</span>
                    <span>{prob_pct:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width: {prob_pct:.1f}%; background-color: {bar_color};"></div>
                </div>
            </div>
            """
        )
    st.markdown(
        f'<div class="rg-card"><div class="section-title">Class Probability Breakdown</div>{"".join(prob_rows)}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Review Submitted Crash Inputs"):
        review_rows = [
            {"Field": key, "Value": str(val)}
            for key, val in st.session_state.data.items()
        ]
        review_rows.extend(
            [
                {"Field": "Derived: Time_of_day", "Value": str(features.loc[0, "Time_of_day"])},
                {"Field": "Derived: Is_Weekend", "Value": str(int(features.loc[0, "Is_Weekend"]))},
                {"Field": "Derived: High_Casualty", "Value": str(int(features.loc[0, "High_Casualty"]))},
            ]
        )
        st.dataframe(pd.DataFrame(review_rows), hide_index=True)

    col_new, col_home = st.columns(2)
    with col_new:
        if st.button("New Assessment", type="primary", key="result_new_btn"):
            _set_assessment_data(init_defaults(ui_options), target_page="form", step=1)
            st.rerun()
    with col_home:
        if st.button("Back to Home", key="result_home_btn"):
            st.session_state.page = "home"
            st.session_state.step = 1
            st.rerun()


def main() -> None:
    """Configure Streamlit page, load cached artifacts, and dispatch active view."""
    st.set_page_config(
        page_title="RoadGuard AI — Road Accident Severity Triage",
        page_icon="🚦",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    bundle = load_bundle()
    ui_options = load_ui_options()
    _init_session_state(ui_options)

    render_sidebar(bundle)

    page = st.session_state.page
    if page == "form":
        render_form_page(ui_options)
    elif page == "result":
        render_result_page(bundle, ui_options)
    else:
        render_home_page(ui_options)


if __name__ == "__main__":
    main()
