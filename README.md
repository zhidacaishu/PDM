# PDM: Popularity-Interest Disentangled Music Recommendation

This repository contains the public implementation for the article:

> Hongyi Zhao, Jiapeng Liu, Milosz Kadzinski, Jinnan Huang, and Xiuwu Liao. **Herd or heard? Disentangling social influence and personal taste in music listening with a probabilistic topic model.** *Omega*, Volume 144, Article 103612, 2026. https://doi.org/10.1016/j.omega.2026.103612

The model is a probabilistic topic model for implicit music listening data. It separates each listening event into two latent sources: a popularity-driven herd effect and a personal-interest-driven taste effect.

## Repository Contents

```text
.
├── model.ipynb          # Original research notebook
├── pdm.py               # Script-friendly model implementation
├── run_experiment.py    # Command-line training and evaluation entry point
├── utils.py             # Evaluation and topic-quality metrics
├── requirements.txt     # Python dependencies
├── CITATION.cff         # Citation metadata
├── LICENSE              # MIT license
└── README.md
```

## Data

The experiments use the 30Music dataset. The raw dataset is not included in this repository because of size and redistribution constraints. It can be requested or downloaded from:

https://recsys.deib.polimi.it/datasets/

The scripts expect preprocessed CSV files in a local `data/` directory:

```text
data/
├── track_count.csv
├── topic_model_train.csv
└── predict_performance_test.csv
```

Expected columns:

- `track_count.csv`: `serial_number`, `playcount`, `user_count`, and optionally `name` for analysis/visualization.
- `topic_model_train.csv`: `train_set` as a Python-list string of track ids, and `listen_count_intensity` as the discretized user intensity label.
- `predict_performance_test.csv`: `test_set` as a Python-list string where the first item is the held-out positive track and the remaining items are negative candidates.

## Installation

A fresh virtual environment is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For CUDA acceleration, install the PyTorch build matching your local CUDA version from https://pytorch.org/get-started/locally/.

## Usage

Run the default experiment after placing the prepared CSV files under `data/`:

```bash
python run_experiment.py --data-dir data --topics 50 --iterations 20 --top-n 5
```

Useful options:

```bash
python run_experiment.py --help
```

The script prints `CR@N`, `NDCG@N`, and the average popularity of the top-1 recommended items.

You can also import the model directly:

```python
from pdm import ProbabilisticDisentangledModel

model = ProbabilisticDisentangledModel(
    num_topics=50,
    alpha=1.0,
    beta=0.01,
    gamma=[1.0, 5.0],
    zeta=0.001,
    delta=1.0,
    track_play_counts=track_play_counts,
    num_tracks=num_tracks,
    candidate_items=candidate_items,
)
model.train(user_events, user_intensity_labels, iterations=20)
recommendations = model.predict(top_n=5)
metrics = model.evaluate(track_user_counts, recommendations)
```

## Notes

- `model.ipynb` preserves the exploratory workflow used during the study.
- `pdm.py` removes hard-coded multi-GPU assumptions from the notebook and is intended for easier reuse.
- Large datasets, generated outputs, checkpoints, and local experiment artifacts are excluded by `.gitignore`.

## Citation

If this repository is useful for your research, please cite:

```bibtex
@article{zhao2026herd,
  title = {Herd or heard? Disentangling social influence and personal taste in music listening with a probabilistic topic model},
  author = {Zhao, Hongyi and Liu, Jiapeng and Kadzinski, Milosz and Huang, Jinnan and Liao, Xiuwu},
  journal = {Omega},
  volume = {144},
  pages = {103612},
  year = {2026},
  doi = {10.1016/j.omega.2026.103612}
}
```

## License

This code is released under the MIT License. See `LICENSE` for details.
