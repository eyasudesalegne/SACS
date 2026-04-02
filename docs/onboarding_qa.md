# Guided Tour QA Checklist

1. Launch the app: `python -m brain_sim.gui3`
2. Open **Help → Guided tour…**
3. Verify the overlay dims the app and blocks clicks on underlying UI.
4. Step 1 highlights the Simulation panel.
5. Next highlights **Run simulation**.
6. Next navigates to **Runs** and highlights the runs table (if present).
7. Next navigates to **Analytics** and highlights the analytics panel.
8. Next navigates back to **Simulation** and highlights **Run analytics** and **Open plots**.
9. Next navigates to **Analytics → 3D Brain Network** and highlights the tab bar.
10. Resize the window; spotlight and callout reposition correctly.
11. Press **Esc**; tour closes and the app remains usable.
12. Re-open the tour; it starts from step 1.

If any step target is missing in a custom layout, the tour should continue with a fallback callout and a warning logged.
