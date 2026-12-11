# Infinite-Chart research

Experiment code and results for **Chart-Conditioned Music Generation with Fixed Timing Anchors for Rhythm Games**.

The framework generates a four-key chart, then generates symbolic music around its note onsets and hold endings. The repository includes the two trained checkpoints, experiment records, ranked Beatmap IDs and fixed song partitions.

The player can vary music styles between loops or keep a selected style. Its drum patterns develop through intro, buildup, chorus and outro. These inference controls use the frozen checkpoints and have separate validation records.

- [Public paper draft](docs/paper.pdf)
- [Anonymous manuscript](docs/paper_anonymous.pdf)
- [Reproduction guide](docs/reproduction.md)
- [Methods and results](docs/research.md)
- [Package verification](docs/verification.md)
- [Phrase-guided arrangement and paired previews](docs/arrangement_policy.md)
- [Music styles and section-based drums](docs/music_styles.md)
- [Player demo](https://github.com/yfc0307/infinite-chart-demo) — planned companion repository

## Start

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m pip install -e ".[dev,ml]"
python scripts/reproduce.py verify
python scripts/reproduce.py summarize
python scripts/reproduce.py audit --quick
```

These commands verify the packaged files, reconstruct a table from the saved results and run a short generation audit with both frozen models. They need no source songs or GPU. New outputs go to `reproduced/`.

For the full frozen generation experiments:

```bash
python scripts/reproduce.py audit
```

Retraining and teacher-forced evaluation need the original chart data and transcription estimates. Follow the [data preparation instructions](docs/reproduction.md). Original recordings, ranked chart files and transcription caches are not redistributed.

Original code is MIT licensed. See [third-party material](THIRD_PARTY.md).

## Author

Yufan Chen, University of Glasgow. Contact: [3225531c@student.gla.ac.uk](mailto:3225531c@student.gla.ac.uk).
