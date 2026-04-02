# Changelog

## UI wording
- Renamed the GUI section **AI Analyzer** to **Reports** across navigation, panels, and dialogs.
- Replaced demo-style phrasing (e.g., “Calling GPT…”) with neutral, professional copy (e.g., “Analyzing…”).
- Rewrote help/intro text to remove chatbot-like tone, “cost” language, and marketing-style claims.

## Labels and capitalization
- Standardized titles and section headers to Title Case (“Reports”).
- Standardized button text to sentence case where applicable.

## Removed AI artifacts
- Removed “GPT-backed” wording and “AI Analyzer” headings from visible report content.
- Updated report headings to remove “GPT”/“AI” branding while preserving the same artifacts and behavior.

## Error dialog polish
- Reworded authentication and configuration messages to be short, user-facing, and provider-neutral by default.

## Comment and docstring cleanup
- Shortened or replaced tutorial-like docstrings that read like LLM explanations.
- Kept only high-signal notes relevant to maintenance and UI behavior.

## Typography standardization
- Use system default application font and theme-driven point-size scaling.
- Remove per-widget pixel font overrides; apply role-based fonts for titles/captions.
- Use system fixed-width font for the log viewer without hardcoding families.

## Interaction polish
- Fixed Connectome/Plasticity dialogs to use the shared message-with-details widget reliably.
- Reduced punctuation noise in the 3D network placeholder text.
- Humanized analytics metric titles in the details pane and clarified category and status labels.

## Internal keys and artifact labels
- Replaced prominent artifact filenames in the in-app help with clean, user-facing labels.
- Humanized metric keys in the analytics summary output.
- Reduced raw artifact filenames in tooltips and error strings where they were not necessary.

## Typography
- Added `apply_typography_recursive()` with lightweight role inference (objectName prefixes and widget types).
- Re-applied typography after theme/font changes to keep panels consistent.
- Updated the Calibration panel to use typography roles instead of inline font-weight styles.

## Copy & capitalization
- Added `brain_sim/gui/ui_strings.py` to centralize core UI strings and enforce terminology (“Reports”).
- Updated navigation labels and Help menu wording to match the UI style guide.

## Humanized labels
- Expanded neuroscience acronym handling in `humanize_key()` (e.g., mPFC, vmPFC, dACC, CeA, BLA, Hz).

## Calibration UI
- Replaced the raw JSON-first layout with a targets summary table and a “View raw JSON” toggle.
- Added an Artifacts row with Open/Copy/ReveaI actions without showing filenames as headings.

## Spacing tokens
- Added `brain_sim/gui/design_tokens.py` and applied standard margins/spacings in key widgets.

## Packaging/resource safety
- Added `brain_sim/gui/resources.py` with `resource_path()`/`ensure_resource_exists()` for dev + frozen builds.
- Added a startup sanity check for required bundled resources (friendly dialog + logged details).
