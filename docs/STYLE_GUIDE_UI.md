# UI Copy Style Guide

This project follows a consistent, research‑tool voice.

## Capitalization

- **Sidebar navigation:** Title Case
- **Page titles / section headers:** Title Case
- **Buttons:** Sentence case
- **Help text and disclaimers:** Sentence case with periods

## Punctuation

- Use **“…”** only for actions that open a dialog (e.g., **Open…**, **Choose…**).
- Avoid developer punctuation in primary UI copy: limit slashes, parentheses, and raw symbols.
- Prefer plain language: “and” over “&”, “or” over “/”.

## Terminology

- Use **Reports** for the optional language‑model based reporting feature.
- Avoid “AI”, “Analyzer”, “GPT” in visible UI.
- In error dialogs, do not show HTTP codes or provider names in the primary message.
  Provide those in **Details**.

## Internal keys and filenames

- Never show internal keys (snake_case) as primary text.
- Never show raw filenames as headings.
- If needed for reproducibility, show keys/filenames in tooltips, captions, or a “Details” expander.
