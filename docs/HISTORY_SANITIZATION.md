# Git History Sanitization Record (Pre-Public Release)

Before making this repository public, a single-pass `git-filter-repo` rewrite was executed on `main` (from a verified local mirror backup outside the repository) strictly for compliance and privacy hygiene. **Zero code, protocol rules, data artifacts, model weights, or reported metrics were altered.**

## Scope & Reason

1. **Redistribution compliance (WDC for Geomagnetism, Kyoto):** Removed two legacy raw `Dst` CSV blobs from historical commits (`data/catalog/dst_hourly.csv`, 14.25 MB, and `data/catalog/dst_hourly_with_quality.csv`, 16.00 MB), which had previously been untracked in commit `6712e8d` (`f1fcc04`). Users can obtain the hourly `Dst` index directly from WDC Kyoto (`doi:10.17593/14515-74000`).
2. **Email privacy:** Replaced personal email metadata with the GitHub noreply address (`137696102+Aarush2099@users.noreply.github.com`) for both author and committer across all 52 commits.
3. **Repository footprint:** `.git` size dropped from **8.63 MB** (`9,047,463` bytes) to **4.29 MB** (`4,494,869` bytes).

## Pre-Registration Integrity & OpenTimestamps

- All commit author timestamps were preserved verbatim.
- `docs/PREREG_v1.2.0.md` is byte-for-byte unchanged (`SHA-256: cb639803b208584c51da4ea4928b54679e85e0c271808f14934a7b6ac0d2c8d8`). The digest in `docs/PREREG_v1.2.0.md.ots` matches independently of Git commit hashes. The upgraded receipt anchors the digest in Bitcoin blocks 981353 and 981360 after the first NCEI download. See [timestamp status](RELEASE_READINESS.md#publication-order).
- Locked manifest references to `c8612db7769320b5092c0580b488ff510b5266ef` (in `data/raw/ncei/MANIFEST_ncei.json`, `docs/SECONDARY_EVAL_v1.2.0.md`, and `docs/RESULTS_TABLES.md`) refer to the pre-sanitization commit SHA of `docs(prereg): pre-register Secondary Evaluation v1.2.0`; its sanitized equivalent is `5ee4384`.

## Old → New Commit SHA Mapping (Key Milestones)

| Milestone | Old SHA | New SHA | Author Timestamp (verbatim) |
| --- | --- | --- | --- |
| Storm catalog `v1.0` | `37bd904` | `1d44811` | `2026-12-22T00:49:12+05:30` |
| Lock storm splits `v1.0.1` | `810f1fc` | `44cdaf4` | `2026-12-22T00:54:44+05:30` |
| Untrack WDC Kyoto CSVs | `6712e8d` | `f1fcc04` | `2026-12-22T17:27:55+05:30` |
| Protocol `v1.1.3` (Phase 3C) | `50617de` | `a287c90` | `2026-12-23T18:11:49+05:30` |
| Protocol `v1.1.4` (unseal lock) | `2b6f0bb` | `d4a798d` | `2026-12-23T18:41:15+05:30` |
| One-shot frozen Primary Test | `bad8d06` | `5466ed7` | `2026-12-23T19:15:40+05:30` |
| `PREREG_v1.2.0.md` (+ `.ots`) | `c8612db` | `5ee4384` | `2026-12-24T03:03:20+05:30` |
| Phase 7A (`v1.2.0` Secondary) | `2f907ef` | `9d7975d` | `2026-12-24T03:15:12+05:30` |
| Phase 7B (Physics Realism) | `40acd73` | `8dacacb` | `2026-12-24T03:25:24+05:30` |
| Phase 7B.1 (256-tap fix & v2) | `8bda58f` | `7e1f2fa` | `2026-12-25T04:06:30+05:30` |
| Phase 6A (Figures & tables) | `fd82946` | `6f2be71` | `2026-12-25T04:52:13+05:30` |
| Phase 6B (Release prep) | `c04ec07` | `283b08c` | `2026-12-25T05:02:19+05:30` |

## Verification Summary

- `git log --all --stat -- data/catalog/dst_hourly.csv data/catalog/dst_hourly_with_quality.csv`: **0 commits**
- Unique author/committer identities across all commits: **only** `Aarush <137696102+Aarush2099@users.noreply.github.com>`
- Secret / personal-path / Holdout scan: **0 hits**
- Full reproducibility check (`python scripts/reproduce.py`) and test suite (`pytest -v`): executed cleanly after sanitization (results recorded in the commit / release verification log).
