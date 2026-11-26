
import torch


def clone_state(state):
    return {key: value.detach().clone() for key, value in state.items()}


def _flatten(state):
    return torch.cat([value.detach().reshape(-1).float() for value in state.values()
                      if value.is_floating_point()])


def select_neighbors(history, client_id, k):

    if not history or client_id not in history:
        return []
    candidate = _flatten(history[client_id])
    candidate_norm = torch.linalg.vector_norm(candidate)
    ranks = []
    for other_id, state in history.items():
        if other_id == client_id:
            continue
        other = _flatten(state)
        denom = candidate_norm * torch.linalg.vector_norm(other)
        cosine = (torch.dot(candidate, other) / denom).item() if denom.item() else 0.0
        ranks.append((-cosine, other_id))
    ranks.sort()
    return [other_id for _, other_id in ranks[:k]]


def neighbor_direction(history, client_id, k, global_state):
    selected = select_neighbors(history, client_id, k)
    if not selected:
        return {key: torch.zeros_like(value) for key, value in global_state.items()}
    return {key: torch.stack([history[j][key] - value for j in selected]).mean(dim=0)
            for key, value in global_state.items()}


def guided_start(global_state, best_state, direction, beta):

    return {key: value + torch.rand_like(value) *
            ((1 - beta) * (best_state[key] - value) + beta * direction[key])
            for key, value in global_state.items()}


def top_m_aggregate(uploads, scores, m):

    chosen = sorted(uploads, key=lambda i: (-scores[i], i))[:m]
    if len(chosen) != m:
        raise ValueError('not enough uploaded models for top_m')
    aggregate = {key: torch.stack([uploads[i][key] for i in chosen]).mean(dim=0)
                 for key in uploads[chosen[0]]}
    return aggregate, chosen
