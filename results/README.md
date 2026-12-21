# Results

Finished outputs that something depends on: a paper figure, a number quoted in a
talk, a baseline to compare a later code change against. Everything else the code
writes (`mu_g_*/`, scan folders, per-temperature plots, caches) stays ignored by
git, because the code regenerates it.

## Adding a result

```bash
python save_result.py axial_T_scan_mu0 \
    mu_g_440/axial_temperature_scan/axial_temperature_scan_summary.csv \
    mu_g_440/axial_temperature_scan/axial_peak_positions_vs_temperature.png \
    mu_g_440/axial_temperature_scan/scan_parameters.txt \
    --note "default axial scan, mu = 0"
git add results/<date>_axial_T_scan_mu0
```

This copies the files into `results/<YYYY-MM-DD>_<name>/` and writes `provenance.json`:

| field | meaning |
|---|---|
| `git_commit`, `git_branch` | code that produced the files |
| `uncommitted_changes` | `true` if there were uncommitted edits or untracked files; edits to tracked files are saved as `uncommitted.patch` |
| `untracked_files` | untracked (non-ignored) files, e.g. a new script, which a checkout of `git_commit` would not have |
| `saved_at`, `command` | when and how the result was saved |
| `sources` | where each file came from |
| `note` | what the result is |

To reproduce a result, check out `git_commit` (apply `uncommitted.patch` if there is
one) and rerun with the parameters saved alongside it.

## Conventions

- Commit the code first, then save the result, so `uncommitted_changes` is `false`.
  Untracked files are only listed, not saved.
- Save the parameters with the data (`scan_parameters.txt`, `*_params_*.csv`).
- Results are never overwritten: a rerun gets a new name or date, so old and new can be compared.
  `--force` replaces one deliberately.
- Keep it small. Files over 5 MB are refused; put large datasets in a GitHub release or
  on Zenodo and link them from the `note`.
