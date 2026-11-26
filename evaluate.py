
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def evaluate_model(model, dataset, *, device, batch_size=20):
    if len(dataset) == 0:
        raise ValueError('cannot evaluate on an empty dataset')
    was_training = model.training
    model.eval()
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += F.cross_entropy(logits, labels, reduction='sum').item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
    model.train(was_training)
    return 100.0 * correct / len(dataset), total_loss / len(dataset)
