import torch
import torch.nn as nn
from tqdm import tqdm

def train(model, dataloader, optimizer, loss_fn, device, max_norm):
    model.train()
    total_loss = 0.0
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for X, y in progress_bar:
        X, y = X.to(device), y.to(device)
        
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        
        total_loss += loss.item()

        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    return total_loss / len(dataloader)