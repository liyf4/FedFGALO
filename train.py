
import copy
import csv
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms
import torchvision

from client import train_model
from config import args_parser
from data import partition_clients, split_auxiliary
from evaluate import evaluate_model
from models import CNN_v1, CNN_v2, MLP, weight_init
from server import (clone_state, guided_start, neighbor_direction,
                    top_m_aggregate)


def load_dataset(name, data_root):
    if name in ('mnist', 'fashion-mnist'):
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.5,), (0.5,))])
        dataset_class = datasets.MNIST if name == 'mnist' else datasets.FashionMNIST
        channel_count = 1
    elif name == 'cifar':
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
        dataset_class = datasets.CIFAR10
        channel_count = 3
    else:
        raise ValueError(f'unknown dataset {name}')
    root = Path(data_root) / name
    train = dataset_class(str(root), train=True, download=True, transform=transform)
    official_test = dataset_class(str(root), train=False, download=True, transform=transform)
    return train, official_test, channel_count


def make_model(args, image_shape):
    if args.model == 'mlp':
        return MLP(dim_in=int(np.prod(image_shape)), dim_hidden=200, dim_out=args.num_classes)
    if args.dataset == 'cifar':
        return CNN_v2(args)
    return CNN_v1(args)


def run_experiment(train_dataset, official_test, args):

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    args.num_classes = len(set(int(x) for x in train_dataset.targets))
    args.num_channels = train_dataset[0][0].shape[0]

    refinement, scoring, client_pool = split_auxiliary(
        train_dataset, per_class=args.classwise, score_fraction=args.score_fraction, rng=rng)
    partitions = partition_clients(client_pool, args.num_users, args.sampling,
                                   rng=rng, dirichlet_alpha=args.dirichlet_alpha)
    assert not (set(refinement.indices) & set(scoring.indices)
                or set(refinement.indices) & set(client_pool.indices)
                or set(scoring.indices) & set(client_pool.indices))
    model = make_model(args, train_dataset[0][0].shape).to(device)
    model.apply(weight_init)
    global_state = clone_state(model.state_dict())
    best_state = clone_state(global_state)
    best_score, _ = evaluate_model(model, scoring, device=device, batch_size=args.bs)

    history = {}  
    beta = args.beta_init
    records = []
    for round_number in range(args.rounds):
        uploads, scores = {}, {}
        for client_id in range(args.num_users):
            direction = neighbor_direction(history, client_id, args.neighbors, global_state)
            initial = guided_start(global_state, best_state, direction, beta)
            local_model = copy.deepcopy(model)
            local_model.load_state_dict(initial)
            train_model(local_model, Subset(client_pool, partitions[client_id]),
                        device=device, epochs=args.local_ep, batch_size=args.local_bs,
                        lr=args.lr, order=args.fogd_alpha, history=args.fogd_hist,
                        correction=args.fogd_beta)
            uploads[client_id] = clone_state(local_model.state_dict())
            scores[client_id], _ = evaluate_model(local_model, scoring,
                                                   device=device, batch_size=args.bs)

        aggregate, selected = top_m_aggregate(uploads, scores, args.top_m)
        history = uploads
        model.load_state_dict(aggregate)
        train_model(model, refinement, device=device, epochs=args.server_ep,
                    batch_size=args.server_bs, lr=args.server_lr,
                    order=args.server_alpha, history=args.server_hist,
                    correction=args.server_beta)
        global_state = clone_state(model.state_dict())
        global_score, _ = evaluate_model(model, scoring, device=device, batch_size=args.bs)
        if global_score >= best_score:
            best_score = global_score
            best_state = clone_state(global_state)
        test_accuracy, test_loss = evaluate_model(model, official_test,
                                                   device=device, batch_size=args.bs)
        records.append(dict(round=round_number + 1, test_accuracy=test_accuracy,
                            test_loss=test_loss, scoring_accuracy=global_score,
                            beta=beta, selected_clients=selected))
        print(f'Round {round_number + 1}/{args.rounds}: '
              f'official test accuracy={test_accuracy:.2f}%, '
              f'scoring accuracy={global_score:.2f}%')
        beta = max(args.beta_min, beta * args.beta_decay)

    sizes = dict(refinement=len(refinement), scoring=len(scoring), clients=len(client_pool),
                 official_test=len(official_test))
    return records, sizes


def main(argv=None):
    args = args_parser(argv)
    train_dataset, official_test, _ = load_dataset(args.dataset, args.data_root)
    records, split_sizes = run_experiment(train_dataset, official_test, args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = vars(args).copy()
    config_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:10]
    stem = f'FedFGALO_{args.dataset}_{args.sampling}_seed{args.seed}_{config_hash}'
    with (output_dir / f'{stem}.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=('round', 'test_accuracy', 'test_loss',
                                                   'scoring_accuracy', 'beta', 'selected_clients'))
        writer.writeheader()
        for record in records:
            writer.writerow({**record, 'selected_clients': json.dumps(record['selected_clients'])})
    with (output_dir / f'{stem}.json').open('w', encoding='utf-8') as file:
        json.dump({'arguments': configuration, 'split_sizes': split_sizes,
                   'environment': {'python': platform.python_version(),
                                   'torch': torch.__version__,
                                   'torchvision': torchvision.__version__,
                                   'numpy': np.__version__}}, file, indent=2)
    print(f'Results saved in {output_dir.resolve()}')


if __name__ == '__main__':
    main()
