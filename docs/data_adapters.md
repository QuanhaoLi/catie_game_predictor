# Dataset adapters

New sources should be adapted to the project's canonical player-view contract rather than changing model inputs to match each source. Keep source collection, event filtering, rating policy, and packing as separate steps, and write a manifest containing source hashes and split rules.

## Canonical packed view

The binary `ROW` layout is defined in `data_processing/common/schema.py` and remains 612 bytes per row:

| Field | Meaning |
|---|---|
| `g` | Stable target game ID |
| `pid` | Dataset-local player-view ID; do not join across datasets without a stable account ID |
| `side` | `0=white`, `1=black` |
| `y` | Target player's result: `0=win`, `1=draw`, `2=loss` |
| `r` | Target player's pregame rating proxy |
| `t` | UTC target start time in seconds |
| `eid` | Event ID, or `0` for non-event games |
| `hist` | The 15 historical game IDs in chronological order |
| `x` | `float32[16,7]` player-view features |

Feature columns are: player-minus-opponent rating, mean rating, win/draw/loss indicators, base seconds, increment seconds. History occupies tokens 0–14. Token 15 is the target; its outcome indicators must be zero. Labels and probabilities are converted to white orientation only at evaluation boundaries.

## Existing source adapters

- **Development and final-training packs:** `data_processing/development/` builds from the indexed monthly archives using the configured rating policies and date splits.
- **Titled Tuesday:** `data_processing/titled_tuesday/` gets target IDs from the frozen official event catalog. Player archives provide completed-game metadata, prior history, and lagged rating evidence. Only official catalog test IDs can become targets; archive context games are not targets.
- **Regular Blitz samples:** adapters under `data_processing/regular_blitz/` or the corresponding evaluation package should preserve rated Standard Blitz chronology, tournament exclusions, local-to-source ID evidence, and the 15-game history window.

The 2026 TT pack intentionally stores feature arrays, sample metadata, and labels separately. Its adapter joins them by `sample_id`, checks all 15 history IDs and pregame rating-source times, then presents the same player-view semantics to evaluation code.

## Adding a different source

1. Write a source-specific adapter under the appropriate `data_processing/` subfolder.
2. Resolve account IDs and game IDs within that source. Keep source-local IDs separate from project IDs unless a stable mapping is documented.
3. Enforce UTC time boundaries, result orientation, rating-proxy timing, target-history chronology, and event/split status before packing.
4. Produce canonical records or the equivalent feature/label/index triplet. Preserve rejected targets and reasons in an audit table.
5. Add source hashes and row/view/game counts to a manifest, then add synthetic tests for orientation, chronology, target masking, and duplicate handling.
6. Reuse the existing scorer only after the adapter passes those checks. Never fit normalization or recalibrate on a final test split.

Adapters should not silently fill missing ratings, skip invalid games inside the 15-game history, reverse labels twice, or treat archived context games as test targets.
