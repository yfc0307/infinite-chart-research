# Infinite-Chart research

Experiment code and results for **Chart-Conditioned Music Generation with Fixed Timing Anchors for Rhythm Games**.

The framework generates a four-key chart, then generates symbolic music around its note onsets and hold endings. The current prediction results summarize training seeds 67, 114514 and 1919810 across five model conditions. The repository includes selected checkpoints, experiment records, ranked Beatmap IDs and fixed song partitions.

The local player can vary music styles between loops or keep a selected style. Its drum patterns develop through intro, buildup, chorus and outro. These inference controls use the frozen checkpoints and have separate validation records.

- [Named manuscript](docs/paper.pdf)
- [Anonymous manuscript](docs/paper_anonymous.pdf)
- [Current results reproduction](docs/seed67_reproduction.md)
- [Local-player reproduction](docs/reproduction.md)
- [Collection of the 1,067 ranked charts](docs/data_collection.md)
- [Methods and results](docs/research.md)
- [Three-seed generator results](docs/generator_replication_results.md)
- [Music prediction comparisons](docs/comparison_results.md)
- [Earlier comparison reproduction](docs/music_comparison_reproduction.md)
- [Earlier LSTM reproduction](docs/lstm_reproduction.md)
- [Earlier generator replication](docs/generator_seed_reproduction.md)
- [Baseline comparison plan](docs/baseline_comparison_plan.md)
- [Package verification](docs/verification.md)
- [Phrase-guided arrangement and paired previews](docs/arrangement_policy.md)
- [Music styles and section-based drums](docs/music_styles.md)

The companion local player package runs on a personal computer.

## Start

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m pip install -e ".[dev,ml]"
python scripts/replay_seed67_replication.py verify
python scripts/replay_seed67_replication.py summarize --split val
python scripts/replay_seed67_replication.py summarize --split test
```

These commands verify the current experiment and recompute its saved prediction summaries. They need no source songs or GPU. New outputs go to `reproduced/`.

The local player retains its packaged seed-20261211 checkpoints. Its runtime checks remain available:

```bash
python scripts/reproduce.py verify
python scripts/reproduce.py audit --quick
```

The [current reproduction guide](docs/seed67_reproduction.md) also provides generation commands for the seed-67 checkpoints. Retraining and teacher-forced evaluation need matching prepared data. Original recordings, ranked chart files and transcription caches are not redistributed.

Original code is MIT licensed. See [third-party material](THIRD_PARTY.md).

## Author

Yufan Chen, University of Glasgow. Contact: [3225531c@student.gla.ac.uk](mailto:3225531c@student.gla.ac.uk).
