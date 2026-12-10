# Releasing v1.0.0 with a Zenodo DOI

Nothing here has been done yet. The order matters: Zenodo only archives releases created *after* the
integration is switched on.

1. **Check the metadata.** `CITATION.cff` and `.zenodo.json` must agree on version (`1.0.0`), title and author.
   Set `date-released` in `CITATION.cff` to the day you publish. Zenodo reads `.zenodo.json` in preference to
   `CITATION.cff`. Validate with `cffconvert --validate -i CITATION.cff`.
2. **Check the code.** CI green on `main`; `pytest -q tests` passes locally; `results/` is what the paper quotes.
3. **Enable the Zenodo GitHub integration.** Sign in at https://zenodo.org with GitHub, open
   *Account → GitHub* (https://zenodo.org/account/settings/github/), click *Sync now*, and switch on
   `sandeepvijayarao09/closed-loop-bps`.
4. **Build the artifacts asset** (optional but referenced by the README):
   `./run_all.sh` (or an existing `artifacts/`), then `scripts/make_release_asset.sh v1.0.0`
   → `dist/closed-loop-bps-artifacts-v1.0.0.tar.gz` and `dist/SHA256SUMS`.
5. **Create the GitHub release.** Tag `v1.0.0` on the commit to archive, title `v1.0.0`, attach the two `dist/`
   files, publish (web UI, or `gh release create v1.0.0 dist/closed-loop-bps-artifacts-v1.0.0.tar.gz
   dist/SHA256SUMS --title v1.0.0 --notes "..."`). Zenodo archives the tagged source within minutes.
6. **Record the DOI.** Zenodo mints a version DOI (this release) and a concept DOI (all versions). Add the version
   DOI to `CITATION.cff` (`doi:` field), a DOI badge to the README, and the README "Reproduce" note that the
   artifacts tarball is published. Cite the version DOI in papers. Commit these on `main` (no new tag needed).
