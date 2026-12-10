# Why some frozen round 2 tasks are left out of the thesis

The results of these tasks remain in `delegation_frozen_round2.md` and `delegation_frozen_round2_runs.csv`,
but they are not included in the thesis tables.

## pac4j and jMetal

In these multi-module repositories, test repairs in modules other than the tested one were still present,
already updated to the newer versions. This may have led to the models performing better there.

## Wikidata-Toolkit

Its runs were interrupted.

## graphhopper and katharsis (kept)

These are multi-module repositories too. Their runs were audited, and the models did not look inside any
repaired module, so they are kept.
