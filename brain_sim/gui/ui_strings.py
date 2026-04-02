"""Centralized user-facing UI strings.

Style guide summary
- Sidebar navigation: Title Case
- Buttons: Sentence case
- Section headers: Title Case
- Help text: Sentence case with periods
- Ellipses: only for actions opening dialogs
- Terminology: use "Reports" (avoid AI/GPT wording in visible UI)
"""

from __future__ import annotations


class UIStrings:
    # App
    # Keep short for window chrome and screenshots.
    APP_TITLE = "Schematic Anxiety-Circuit Simulation"

    # Short brand mark used in the left navigation header.
    # (Full title remains available via tooltip/window title.)
    APP_ACRONYM = "SACS"

    # Friendly, publication-presentable names for analytics suites.
    # Keys must match suite/analysis names in brain_sim.analytics.builtin.
    SUITE_LABELS = {
        "basic_summary": "Basic summary",
        "comparison_effects": "Condition comparison (effects)",
        "dynamics": "Dynamics (PSD, autocorr, changepoints)",
        "network": "Network metrics (FC / coupling)",
        "treatment_phase": "Treatment phases (pre/during/post)",
        "uncertainty": "Robustness (seed / parameter sweeps)",
        "proxy_indices": "Proxy indices (unitless)",
        "event_analysis": "Event analytics (spikes/bursts)",
        "directed_influence": "Directed influence (lags / Granger*)",
        "calibration": "Calibration to targets",
    }

    # Short hover help for suites. Keep honest; avoid clinical language.
    SUITE_TOOLTIPS = {
        "basic_summary": "Quick descriptive stats for selected signals (proxy; exploratory).",
        "comparison_effects": "Compare baseline vs condition across runs/seeds. Effect sizes + bootstrap CIs.",
        "dynamics": "Time-series dynamics: PSD (Welch), autocorrelation, lightweight changepoints.",
        "network": "Graph metrics + functional connectivity (static; sliding-window optional).",
        "treatment_phase": "Pre/during/post summaries if treatment phases are present.",
        "uncertainty": "Small sweeps and sensitivity screening (cheap first pass).",
        "proxy_indices": "Composite proxy scores with stored weights + normalization (not clinical).",
        "event_analysis": "Spike/burst statistics if spikes are available; otherwise skips with a warning.",
        "directed_influence": "Lagged correlation; optional Granger if available (*exploratory).",
        "calibration": "Fit bounded weights to user targets; logs constraints + residuals (not biological inference).",
    }

    # Navigation (Title Case)
    NAV_SIMULATION = "Simulation"
    NAV_RUNS = "Runs"
    NAV_VALIDATION = "Validation"
    NAV_CALIBRATION = "Calibration"
    NAV_ANALYTICS = "Analytics"
    NAV_COMPARE = "Compare"
    NAV_ROBUSTNESS = "Robustness"
    NAV_EXPORT = "Export"
    NAV_REPORTS = "Reports"
    NAV_SETTINGS = "Settings"

    # Common
    NO_RUN_LOADED = "No run loaded. Select a run in Runs to view plots and reports."
    ANALYZING = "Analyzing…"
    GENERATING = "Generating…"
    LOADING = "Loading…"

    # Menus
    MENU_HELP = "Help"
    MENU_HELP_GUIDED_TOUR = "Guided tour…"
    MENU_HELP_HELP = "Help"
    MENU_HELP_ABOUT = "About"

    # Reports errors
    REPORTS_UNAVAILABLE_TITLE = "Reports unavailable"
    REPORTS_RATE_LIMIT = "The report service is temporarily busy. Please wait a moment and try again."
    REPORTS_NETWORK = "The report service could not be reached. Check your network settings and try again."
    REPORTS_GENERIC_FAIL = "Reports could not be generated. You can view details if needed."

    # Calibration
    CAL_TITLE = "Calibration"
    CAL_DISCLAIMER = "Calibration adjusts parameters within bounds and does not imply biological validity."
    CAL_TARGETS_HEADER = "Targets"
    CAL_FIT_HEADER = "Fit report"
    CAL_BTN_GENERATE_TARGETS = "Generate targets"
    CAL_BTN_RUN_FIT = "Run fit"
    CAL_BTN_VIEW_RAW = "View raw JSON"
    CAL_ARTIFACTS_HEADER = "Artifacts"
    CAL_BTN_OPEN_TARGETS = "Open targets"
    CAL_BTN_COPY_PATH = "Copy path"
    CAL_BTN_REVEAL = "Reveal in Explorer"
    CAL_STATUS_LOADED = "Targets: loaded"
    CAL_STATUS_MISSING = "Targets: not available"
