import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

def train_one_epoch(model, dataloader, optimizer, criterion, device, scaler=None):
    model.train()
    running_loss = 0
    preds = []
    targets = []

    for spatial, freq, label in tqdm(dataloader, desc="Training"):
        spatial, freq, label = spatial.to(device), freq.to(device), label.to(device)
        optimizer.zero_grad()

        with autocast(enabled=scaler is not None):
            outputs = model(spatial, freq)
            loss = criterion(outputs, label)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * spatial.size(0)
        preds.append(outputs.softmax(dim=1).detach().cpu())
        targets.append(label.detach().cpu())

    avg_loss = running_loss / len(dataloader.dataset)
    preds = torch.cat(preds)
    targets = torch.cat(targets)

    return avg_loss, preds, targets


@torch.no_grad()
def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0
    preds = []
    targets = []

    for spatial, freq, label in tqdm(dataloader, desc="Validation"):
        spatial, freq, label = spatial.to(device), freq.to(device), label.to(device)

        outputs = model(spatial, freq)
        loss = criterion(outputs, label)

        running_loss += loss.item() * spatial.size(0)
        preds.append(outputs.softmax(dim=1).cpu())
        targets.append(label.cpu())

    avg_loss = running_loss / len(dataloader.dataset)
    preds = torch.cat(preds)
    targets = torch.cat(targets)

    return avg_loss, preds, targets
