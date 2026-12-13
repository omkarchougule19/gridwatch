# Report proofread: first pass (Trupti, Nov 23)

Checked `docs/report_draft.md` (commit 49d3d45) against `reports/metrics_y_price_final.csv` and `reports/significance_y_price_final.csv`. A second pass is still due once the 8 `[TODO]`s are filled.

**Numbers:** all headline numbers match the CSVs: test PR-AUCs and CIs, p-values, MISO 77% recall / 17% precision / 78% event recall / 5.8 false alarms per week, curated MISO 0.568, Chronos fine-tuned vs zero-shot p = 0.18.

## Fix before submission
| Where | Issue | Suggested fix |
|---|---|---|
| Header, line 3 | "(DRAFT)" and the "Draft notes" block | Delete both |
| Section headings | "(rubric: 15)", "(rubric: 40)" | Delete: internal notes |
| Line 4 | "Team: [names]" | Fill in names + team name |
| §2 table, "Train events / spike hours" | Column shows only one number (105, 101); the val column is headed "events" only | Fill in spike hours (TODO already flagged) or rename the header to "Train events" |
| §4.1 table header | Says "Test PR-AUC [95% CI]", but ERCOT has a CI only for logreg | Add ERCOT CIs from the significance CSV, or note "CI shown for logreg only" |
| §4.1 / §4.4 | The main table's RF (0.076) and XGBoost (0.052) are the *with*-`rel_*` versions, while logreg is *no_rel*. A reader comparing with §4.4 may be confused | Add one footnote: "Tree models shown with scale-free features (their better val setting); logreg without" (confirm with Omkar which setting was selected) |
| §4.6 curated ERCOT column | Omits kNN, which has a *higher* curated ERCOT PR-AUC (0.397) than logreg (0.349); it alerts every hour, though | Add a kNN row with an asterisk, as in §4.1, so it doesn't look cherry-picked |
| §4.2 | The figure is cited as a file path, not a number | Give it a figure number (Figure 12), or cite it as "Appendix figure" |
| Figures | Figure 7 (`07_example_test_week.png`) is never referenced | Reference it in §4.2 or §4.7 ("what a forecast looks like"), or drop it |
| §4.8 | "Average load rose about 17% from 2023 to 2026": 2026 is Jan–Oct only, which skews the average | Add "(2026: Jan–Oct)" |
| References | "Ansari et al. (2024)" is the original Chronos paper; we used **Chronos-2** | Add the Chronos-2 technical report (Ansari et al., 2025) as well (Avni) |
| Abstract | "eight course methods" while the tables show nine rows | Fine as is (Chronos zero-shot/fine-tuned = one method); optionally say "eight methods (nine models)" |

## Open TODOs owned by others (unchanged)
- MISO day-ahead posting time (§2): Ayush
- `checked_by` for the curated windows (§2): Ayush + Avni
- Train spike-hour counts (§2): run `scripts/count_events.py`
- Chronos future-work line, ERCOT p99 note (§4.5, §5): Omkar
- Group contributions; references format: everyone / Avni

## Style
- Consistent: "day-ahead (DA)": define DA once in §2, then use it. Currently "DA" first appears in §4.7 without a definition.
- "val" vs "validation": use "validation" in prose, "val" only in tables.
