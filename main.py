import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import kagglehub

from data.dataset import PFamDataset
from data.padding import pad_collate_fn
from data.tokenization import AminoAcidTokenizer
from model import charRNN
from train import train
from evaluate import evaluate



def main():
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_path = kagglehub.dataset_download(config['data_params']['kaggle_dataset_name'])
    tokenizer = AminoAcidTokenizer()

    train_ds = PFamDataset(data_path, top_families=config['data_params']['top_families'], split='train', tokenizer=tokenizer)
    val_ds = PFamDataset(data_path, split='dev', label2id=train_ds.label2id, tokenizer=tokenizer)

    train_loader = DataLoader(train_ds, batch_size=config['trainer']['batch_size'], shuffle=True, collate_fn=pad_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config['trainer']['batch_size'], collate_fn=pad_collate_fn)

    model = charRNN(
        vocab_size=tokenizer.vocab_size,
        input_size=config['model_params']['input_size'],
        hidden_size=config['model_params']['hidden_size'],
        output_size=config['data_params']['top_families']
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['trainer']['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    writer = SummaryWriter('runs/pfam_experiment')

    # 4. LOOP
    best_acc = 0
    for epoch in range(1, config['trainer']['epochs'] + 1):
        train_loss = train(model, train_loader, optimizer, criterion, device, config['trainer']['max_grad_norm'])
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')

    writer.close()

if __name__ == "__main__":
    main()