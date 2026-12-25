# Solhelm v1.2.0 release checklist

**Research Prototype — Not for Operational Grid Control.** Keep the repository private until the privacy and scientific disclosure checks below are complete. The release covers code, derived tables, figures and replay examples. A public checkout alone cannot reconstruct the research cache.

## Split audit

The 72-hour rule applies to the gap between the end of one padded catalog window and the start of another assigned to a different partition. The chronological boundaries clear that rule.

| Partition | Events before quality checks | Gap to next partition |
| --- | ---: | ---: |
| Training, DST0319–DST0372 | 54 | 4,497 h |
| Calibration, DST0373–DST0416 | 44 | 5,380 h |
| Primary test, DST0417–DST0444 | 28 | — |

Internal validation separated storm IDs but did not enforce the time buffer. Training has seven short cross-fold gaps at H=30 and eight at H=60. Calibration has one at each horizon. The table covers both horizons except where marked. Training assignments are reconstructed from the out-of-fold row counts and deterministic group splitter. The H=30 fold sizes match the saved CV summary. Calibration assignments come directly from the locked offsets file.

| Diagnostic | Event pair | Gap (hours) |
| --- | --- | ---: |
| Training | DST0327 / DST0328 | 38 |
| Training | DST0338 / DST0339 | 0 |
| Training | DST0354 / DST0355 | 66 |
| Training | DST0355 / DST0356 | 36 |
| Training | DST0365 / DST0366 | 35 |
| Training | DST0367 / DST0368 | 0 |
| Training, H=60 only | DST0367 / DST0369 | 45 |
| Training | DST0368 / DST0369 | 0 |
| Calibration | DST0381 / DST0382 | 0 |

Zero means that padded windows touch. This finding alone does not establish shared target rows or quantify bias. It limits claims of independence for the internal diagnostics in Tables 1 and 2. Keep their original numbers and disclose the exception in release notes. Preserve the frozen primary and secondary evaluations separately. For future partitions, group chains of windows less than 72 hours apart before assigning folds and reject any remaining violations before fitting.

## Local verification

Use the project Python 3.12 environment. Run these from the repository root in PowerShell.

```powershell
.venv\Scripts\python.exe scripts/reproduce.py --verify-only
.venv\Scripts\python.exe scripts/check_causality_independent.py
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe scripts/audit_storm_buffers.py
```

The last command intentionally returns 1 on the historical short gaps. It reads the event catalog, training out-of-fold CSVs and calibration assignments without fitting. Investigate any difference from the pairs above. Do not treat this audit as a passing buffer check.

The report verifier checks 95 distinct locked artifacts across three manifests plus four inputs in [report_inputs.json](../configs/report_inputs.json). The OTT hashes match the original manifest. The training CV summary and DST0432 one-minute NCEI series were fingerprinted from the local cache during this audit. These two hashes detect subsequent drift and do not independently establish the original provenance. Keep the event catalog, configuration and code at the same revision.

Run `scripts/reproduce.py` without the flag twice in a disposable checkout with the private cache. Compare all six PNGs, six SVGs, six LaTeX files and three reports byte for byte in the same environment. Preserve the v2 physics report, exact GridEnv corrections, original counterfactuals and v2 lead-time accounting. No retraining, recalibration, threshold relaxation or new telemetry is needed.

## Publication order

**Timestamp status.** The upgraded [OpenTimestamps receipt](PREREG_v1.2.0.md.ots) matches the unchanged preregistration SHA-256 in the [history record](HISTORY_SANITIZATION.md). Alice and Bob anchor it in [Bitcoin block 981353](https://blockstream.info/block/0000000000000000000185df2732cf34f70d4a450a33853aafac972bc1ef0960) at 2026-12-23 21:57:06 UTC. Finney anchors it in [block 981360](https://blockstream.info/block/0000000000000000000013fa47420b123dd099268e7867eafbecd0bd0e36ecea) at 23:36:20 UTC. Both Merkle roots, heights and block times were checked against Blockstream and Blockchain.info.

**Timing limitation.** The [secondary evaluation log](SECONDARY_EVAL_v1.2.0.md) records the GitHub push at 21:33:23 UTC and first NCEI download at 21:34:45 UTC. The first Bitcoin timestamp follows that download by 22 minutes 21 seconds. Blocks 981351 and 981352 intervened. The receipt confirms the document digest but cannot independently establish that preregistration preceded the download.

1. **Privacy first.** Review and commit the release edits on the locally amended branch. Check author and committer identities, file history and release files for personal addresses, user paths, credentials and restricted raw files. The old remote tip contains a personal address in the history note. With explicit approval, replace the private remote branch only after verifying its current tip and protecting any intervening work. Check other references and cached access to the old commit before making the repository public. Keep the pre-scrub mirror offline and private.
2. **Check metadata.** Confirm the release date in `CITATION.cff` matches the actual release. Check the unchanged preregistration digest against [the history record](HISTORY_SANITIZATION.md). Verify the timestamp proof separately. A matching file hash alone does not verify the timestamp. Keep the split caveat, synthetic-grid scope, tail sample sizes and Quebec sensitivity visible.
3. **Publish GitHub only after approval.** Verify the public tree from a fresh checkout. Confirm that raw Kyoto and SuperMAG data, the private cache, credentials and deployment staging files are absent.
4. **Deploy the replay.** Build into an unused directory with `.venv\Scripts\python.exe -B scripts/build_hf_space_bundle.py --output dist/space-v1.2.0`. Use only this clean output. The [Docker Space](https://huggingface.co/docs/hub/spaces-sdks-streamlit) runs on port 7860. Check the Linux build, all four presets, the Gannon 02:06 UTC bus map, download contents and provenance drawer. Record the live URL.
5. **Archive.** [Enable the repository on Zenodo](https://help.zenodo.org/docs/vcs/enable-repository/) and confirm the integration before publishing the GitHub release. Tag the reviewed commit as `v1.2.0` only after approval. Verify that Zenodo archived the correct tag and that the version DOI resolves. Add the verified DOI and Space URL to the README and citation metadata in a follow-up commit. Do not move the tag.

## Deferred work

DST0445–DST0447 remain sealed. Before opening any content, complete the non-holdout SOLAR-1 schema and bin-edge check, publicly commit the v1.3.0 preregistration with code, model and offset hashes, then timestamp and verify that freeze. Observed OTT inputs preclude blind predictions before download. Live mode requires a separate OTT latency assessment. Paper and video work follow release verification.
