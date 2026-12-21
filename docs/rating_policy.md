# Rating policy v2

## Historical tokens

Every historical token uses that historical game's own JSON postgame ratings
for both players and its actual W/D/L result. This is an observed completed
game in the target player's past.

## Training target token

`mixed_rating_proxy_v1` uses the target player's latest rated Standard Blitz
postgame rating whose finish time is strictly before the target start. The
opponent rating is the target game's JSON postgame rating. The target result
mask is zero. This is an approved training proxy and can create label-correlated
measurement error; it is not unbiased or strict pregame data.

## Validation target token

`lagged_both_v1` uses each side's latest known rated Standard Blitz postgame
rating with finish strictly before the target start. The 2025 Nov–Dec Titled
Tuesday candidate set may fetch only the opponent histories needed to resolve
those pregame proxies. Missing or ambiguous sources remain rejected and are
reported; they are not replaced with target-game postgame ratings.

`strict_pregame_v1` is reserved for a future independent, verified pregame
rating source. The current collector does not claim to provide it.

## Planned training input

A future training pack can replace the opponent's target-game postgame rating
with that opponent's latest completed rated Standard Blitz rating before the
target start, using the same source-time rule as `lagged_both_v1`. This requires
collecting and joining additional opponent archives. It was outside the scope of
the one-weekend assignment; the current project treats the resulting rating
proxy difference as small.

## Audit

The training audit compares the mixed opponent proxy with a candidate-cohort
lagged opponent rating where both are available. It reports proxy-to-proxy
differences by outcome, rating band, and absolute Elo difference. These values
must not be described as errors against ground-truth pregame ratings.
