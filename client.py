
import torch
from torch import nn
from torch.utils.data import DataLoader
from optimizer import HybridCaputoSGD


def train_model(model, dataset, *, device, epochs, batch_size, lr, order, history, correction):
    if epochs == 0:
        return model
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    if not len(loader):
        raise ValueError('cannot train on an empty dataset')
    model.train()
    optimizer = HybridCaputoSGD(model.parameters(), lr=lr, alpha=order,
                                 hist_size=history, beta=correction)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    return model
