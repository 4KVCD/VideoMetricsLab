## Summary

What changed and why? Link relevant issues.

## Verification

- [ ] Added a regression test for each bug fix (when feasible); one bug fix per commit
- [ ] Release and Debug unit tests pass (or failures/skips explained below)
- [ ] `scripts\check_clang.ps1` passes for C++ changes (finds the Mac build's warnings on Windows)
- [ ] Persistence and cache compatibility considered
- [ ] Documentation updated for behavior changes
- [ ] No private media, secrets, user settings, or result caches included

Tests run, hardware used, and checks not performed:

## UI changes

Include shareable before/after screenshots in light and dark mode when relevant.

- [ ] Checked in light and dark mode (`vml_appearance_tests` with `VML_UI_SNAPSHOTS`)
- [ ] New controls use standard theme roles (`docs/ARCHITECTURE.md`, "The window's interface")
- [ ] New or changed exports follow `docs/ARCHITECTURE.md`, "Exports" (card quick save or archive export)
