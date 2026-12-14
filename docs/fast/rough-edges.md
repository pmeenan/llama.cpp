# Rough edges - findings log

CUDA, driver, compiler, ggml and tooling bugs, quirks, surprising limits, performance cliffs and missing capabilities encountered while porting llmp's work into this fork. Log the ones that burned real debugging time and will bite again - this is a save-future-you log, not a compliance artifact.

**Before adding:** grep for the API or library involved to avoid duplicates. llmp keeps its own much longer log (`~/src/llmp/docs/rough-edges.md`) and per-project upstream notes (`~/src/llmp/docs/upstream/`); grep those too, since many CUDA and ggml findings were already made there.
**Before debugging weirdness:** check here and in llmp's log first - it may be known.

A good entry says what environment it happened in and what was observed vs. expected; include a reproduction when it's cheap to capture.

Format:

```
## RE-NNN: Title  (YYYY-MM-DD, status: open | fixed-upstream | worked-around | wontfix)
Environment / Repro or measurement / Observed / Expected / Impact / Links
```

Newest first. RE-numbers are never reused.

---

*(no findings yet)*
