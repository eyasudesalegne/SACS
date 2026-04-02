# Reports

The **Reports** generates a post-run analysis report for a selected run folder.
It is designed to be cost-aware and artifact-traceable: by default it sends compact run summaries and records the exact input payload and model metadata in `ai_summary.json`.

## Setup

1. Create / activate your conda environment (e.g. `gad-3d`).
2. Set your OpenAI API key as an environment variable:

Windows (PowerShell):
- `setx OPENAI_API_KEY "YOUR_KEY_HERE"`

Windows (cmd):
- `set OPENAI_API_KEY=YOUR_KEY_HERE`

Optional:
- `OPENAI_MODEL` (default: `gpt-4.1-mini`)
- `OPENAI_TIMEOUT_S` (default: `60`)
- `OPENAI_MAX_OUTPUT_TOKENS` (default: `1200`)

Restart your terminal after `setx` so the environment variable is visible.

## Cost tiers

The analyzer supports two tiers:

### Tier 1 (default, lower cost)
Sends only compact summaries:
- validation summary
- selected run configuration
- key metric summaries (start/end/mean/std/min/max + early/late slope)
- connectome / plasticity / FC summaries (top-N only)

### Tier 2 (Deep dive, higher cost)
Additionally includes *downsampled* time series (<= 300 points) for up to 3 key signals.

In the GUI, enable **“Deep dive (higher cost)”** to use Tier 2.

## Privacy & redaction

- The analyzer does **not** send full raw arrays by default.
- The payload excludes absolute paths where possible and prefers run-local artifact summaries.
- Consider runs to be research data; do not include personally identifying information in run folder names.

## Zero-API fallback (no OPENAI_API_KEY)

If `OPENAI_API_KEY` is not set, the GUI shows a notice and enables **“Generate local summary only”**.
This generates:
- `ai_summary.json`
- `ai_report.md` (template report; no language model call)
- `ai_report.json`

This is useful for offline workflows and debugging.

## Artifacts written into the run folder

- `ai_summary.json` — the exact JSON payload that would be (or was) sent.
- `ai_report.md` — human-readable report.
- `ai_report.json` — best-effort structured parse (sections, bullets, warnings).

## Disclaimer

This feature is for **hypothesis exploration**, not clinical decision making.
Functional connectivity is correlation and should not be interpreted as causality.


## Packaged .exe / GUI configuration

If you run the app as a single Windows .exe, you can configure the API key and model from **Settings → Reports**. The app saves them to a local file:

- `%APPDATA%\\GAD-Sim\\settings.json`

The AI analyzer loads configuration in this order: settings file → environment variables → defaults.

**Important:** the API key is stored on your machine only and is **not** written into run folders or exported reports.
