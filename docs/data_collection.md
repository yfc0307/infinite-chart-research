# Collection of the ranked source charts

The source corpus contains exactly 1,067 ranked native four-key osu!mania charts, associated with 794 byte-distinct recordings and 780 metadata-defined songs. These are the complete retained human-chart cohort from the November 2026 collection. Later chart and music training conversions retain smaller subsets, as reported separately in the manuscript.

## Inventory and acquisition

The official osu! inventory was captured on 23 November 2026 at 09:16:42 UTC. Eligibility covered charts ranked from 1 January 2024 through that snapshot. The search selected ranked native osu!mania charts with four keys. Converted charts were excluded. There were no genre, language or tag restrictions.

Both the official API star rating and the locally recalculated NoMod rating had to be strictly greater than 3 and strictly less than 4. Local recalculation used `rosu-pp-py==3.1.0`. The official beatmap `total_length` field had to be strictly greater than 60 and strictly less than 150 seconds. Every qualifying difficulty was retained. Selection did not choose only one chart or the highest-rated chart from each set.

Official metadata supplied the eligibility fields and chart checksums. Bulk beatmap archives came from osudl.org, supplemented by recorded official downloads and replacements. Archive acceptance required CRC integrity, matching BeatmapIDs, available referenced audio and `.osu` MD5 values matching the official inventory. Retained chart files preserve the original extracted bytes.

| Collection stage | Count |
|---|---:|
| Acquired beatmap sets | 881 |
| Inspected chart files | 4,555 |
| Charts satisfying API eligibility | 1,159 |
| Additional local star-rating exclusions | 0 |
| Excluded for large adjacent BPM changes | 92 |
| Retained charts | 1,067 |

The BPM rule excludes an individual chart if any successive uninherited positive-beat-length timing points satisfy `abs(next_BPM / previous_BPM - 1) > 0.10`. Inherited scroll-velocity points do not count as BPM changes. This collection filter precedes the separate constant-tempo bar conversion used for model training. There was no source-chart minijack or hold-proportion filter.

There were 3,488 distinct excluded chart rows and 3,489 exclusion-reason occurrences. One chart failed both the star-rating and length rules. The overlapping reason counts must not be added as if they were disjoint stages.

## Recordings and song partitions

The duration filter concerns chart metadata. Full audio was retained through byte-verified hardlinks or copies, without cropping or re-encoding. Actual recording durations range from 63.22 to 174.76 seconds, and 55 recordings exceed 150 seconds.

SHA-256 hashes of audio bytes define recording identity. Song grouping links identical recordings, shared positive beatmap-set IDs and normalized artist/title aliases. Connected groups remain in one partition. This automatic metadata grouping does not use acoustic fingerprints or new annotations. The [published song assignments](../data/song_splits.json) remain fixed. The deterministic collection criteria and source cohort are independent of the training seeds.

| Partition | Charts | Recordings | Songs |
|---|---:|---:|---:|
| Training | 855 | 634 | 624 |
| Validation | 100 | 79 | 78 |
| Test | 112 | 81 | 78 |
| Total | 1,067 | 794 | 780 |

## Exact-cohort verification

A read-only audit on 11 December 2026 compared the collection, TSFM preprocessing and Infinite-Chart indexes. All three contain the same 1,067 unique BeatmapIDs, with no additional TSFM chart exclusions or duplicate removals. Every retained chart passed a fresh original-versus-cleaned byte comparison, official MD5 comparison and SHA-256 comparison against the active manifests. All 794 recording identities and the fixed song partitions match.

The audit reused the independently verified collection-time star ratings. It did not recalculate difficulty or rehash raw audio again. The sorted BeatmapID list, encoded as UTF-8 with one ascending ID and LF per line, has SHA-256 `0442240ce5c7b940fd1f29370e542d798d55abce811bca55d2edefb776a5e561`.

The repository provides the [ranked-chart BeatmapIDs](../data/beatmap_ids.txt), [source chart manifest](../data/ranked_charts.jsonl) and [song assignments](../data/song_splits.json) for reproducing the cohort and its partitions.

The [portable provenance report](../experiments/collection_provenance.json) records the checks, source-record hashes, overlapping exclusions and collection counts. The original evidence comprises `protocol.json`, `beatmapsets.json`, `human_preprocessing_audit.json` and `retained_source_verification.json`. The later combined collection report also covered generated charts and was marked incomplete while those outputs were unfinished. Its status does not indicate failure of the independently verified human-chart collection.

Ranked status records the corpus's review-based selection. The collection supplies no new musical-role, section, quality or player-experience labels. The model training conversions and estimated transcription targets are separate processing stages.
