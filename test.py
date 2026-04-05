import torch
import json
import kagglehub
from torch.utils.data import DataLoader

from data.dataset import PFamDataset
from data.padding import pad_collate_fn
from data.tokenization import AminoAcidTokenizer
from model import charRNN
from evaluate import evaluate

def test():
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang chạy kiểm thử trên: {device}")

    data_path = kagglehub.dataset_download(config['data_params']['kaggle_dataset_name'])
    tokenizer = AminoAcidTokenizer()


    train_ds = PFamDataset(data_path, top_families=config['data_params']['top_families'], split='train', tokenizer=tokenizer)
    
    test_ds = PFamDataset(data_path, split='test', label2id=train_ds.label2id, tokenizer=tokenizer)
    test_loader = DataLoader(test_ds, batch_size=config['trainer']['batch_size'], collate_fn=pad_collate_fn)

    model = charRNN(
        vocab_size=tokenizer.vocab_size,
        input_size=config['model_params']['input_size'],
        hidden_size=config['model_params']['hidden_size'],
        output_size=config['data_params']['top_families']
    ).to(device)

    model_path = 'best_model.pth'
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path))
    else:
        model.load_state_dict(torch.load(model_path, map_location=device))
    
    print(f"Đã nạp mô hình từ {model_path}")

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print("\n" + "="*30)
    print(f"KẾT QUẢ TRÊN TẬP TEST:")
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_acc*100:.2f}%")
    print("="*30)

if __name__ == "__main__":
    test()