# FedFGALO Usage

## Installation

Install Python 3 and the dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python train.py --dataset mnist --sampling iid --gpu 0
python train.py --dataset fashion-mnist --sampling noniid_one --gpu 0
python train.py --dataset cifar --sampling noniid_two --gpu 0
python train.py --dataset cifar --sampling dirichlet --gpu 0
```

The selected dataset is downloaded on the first run. Use `--gpu -1` to run on CPU. Set `--data_root` to choose a dataset directory (default: `./data`) and `--output_dir` to choose an output directory (default: `./results`). Run `python train.py --help` to see all options.

Each run writes a CSV file and a JSON file with the same base name. The CSV contains official test accuracy and loss, scoring-set accuracy, the guidance coefficient, and the selected clients for each round. The JSON contains the run settings, split sizes, and environment versions.

## Tests

```bash
python -m unittest discover -s tests -v
```
