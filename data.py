
import numpy as np
from torch.utils.data import Subset


def get_labels(dataset):
    if isinstance(dataset, Subset):
        return get_labels(dataset.dataset)[np.asarray(dataset.indices, dtype=int)]
    targets = dataset.targets
    if hasattr(targets, 'detach'):
        return targets.detach().cpu().numpy()
    return np.asarray(targets)


def split_auxiliary(dataset, per_class=100, score_fraction=0.1, rng=None):

    rng = np.random.default_rng() if rng is None else rng
    labels = get_labels(dataset)
    refinement, scoring, clients = [], [], []
    for label in sorted(np.unique(labels)):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) <= per_class:
            raise ValueError(f'class {label} has too few examples for the auxiliary split')
        remaining = indices[per_class:]
        n_scoring = round(len(remaining) * score_fraction)
        refinement.extend(indices[:per_class].tolist())
        scoring.extend(remaining[:n_scoring].tolist())
        clients.extend(remaining[n_scoring:].tolist())
    return Subset(dataset, refinement), Subset(dataset, scoring), Subset(dataset, clients)


def _divide(indices, users, partitions, rng):

    shuffled = rng.permutation(indices)
    for user, block in zip(users, np.array_split(shuffled, len(users))):
        partitions[user].extend(block.tolist())


def partition_clients(dataset, num_users, method='iid', rng=None, dirichlet_alpha=0.5):

    rng = np.random.default_rng() if rng is None else rng
    labels = get_labels(dataset)
    classes = sorted(np.unique(labels))
    if method == 'iid':
        partitions = {i: [] for i in range(num_users)}
        _divide(np.arange(len(dataset)), list(partitions), partitions, rng)
    elif method in ('noniid_one', 'noniid_two'):
        if num_users % len(classes) or len(classes) < 2:
            raise ValueError('label skew requires a client count divisible by the number of classes')
        group_size = len(classes)
        assigned = {label: [] for label in classes}
        for group_start in range(0, num_users, group_size):
            permutation = rng.permutation(classes)
            offset = int(rng.integers(1, group_size))
            for pos in range(group_size):
                user = group_start + pos
                assigned[permutation[pos]].append(user)
                if method == 'noniid_two':
                    assigned[permutation[(pos + offset) % group_size]].append(user)
        partitions = {i: [] for i in range(num_users)}
        for label in classes:
            _divide(np.flatnonzero(labels == label), assigned[label], partitions, rng)
    elif method == 'dirichlet':
        if dirichlet_alpha <= 0:
            raise ValueError('Dirichlet concentration must be positive')
        for _ in range(10000):
            partitions = {i: [] for i in range(num_users)}
            for label in classes:
                indices = rng.permutation(np.flatnonzero(labels == label))
                probabilities = rng.dirichlet(np.full(num_users, dirichlet_alpha))
                counts = rng.multinomial(len(indices), probabilities)
                boundaries = np.cumsum(counts)[:-1]
                for i, block in enumerate(np.split(indices, boundaries)):
                    partitions[i].extend(block.tolist())
            if all(partitions.values()):
                break
        else:
            raise RuntimeError('could not obtain nonempty Dirichlet clients')
    else:
        raise ValueError(f'unknown allocation: {method}')
    if any(not indices for indices in partitions.values()):
        raise ValueError('a client is empty; increase the dataset size or reduce num_users')
    return partitions
