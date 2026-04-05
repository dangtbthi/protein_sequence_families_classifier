import torch
from torch.utils.data import Dataset
import os
import glob
import pandas as pd
from data.tokenization import AminoAcidTokenizer

class PFamDataset(Dataset):
    def __init__(self, path, top_families=50, split='train', label2id=None, tokenizer=None):
        super().__init__()
        self.tokenizer = tokenizer if tokenizer else AminoAcidTokenizer()
        
        # Sửa đường dẫn để trỏ đúng vào thư mục con của Kaggle
        base_path = os.path.join(path, 'random_split', 'random_split')
        files = glob.glob(os.path.join(base_path, split, 'data-*-of-*'))
        if not files:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu tại {os.path.join(base_path, split)}")
            
        df_list = [pd.read_csv(f) for f in files]
        self.data = pd.concat(df_list, ignore_index=True)
        
        # Xử lý Label Mapping
        if label2id is None:
            top_fams = self.data['family_accession'].value_counts().nlargest(top_families).index.tolist()
            self.label2id = {family: idx for idx, family in enumerate(top_fams)}
        else:
            self.label2id = label2id
        
        # Lọc dữ liệu
        self.data = self.data[self.data['family_accession'].isin(self.label2id.keys())].copy()
        self.data['label'] = self.data['family_accession'].map(self.label2id)
        self.data.reset_index(drop=True, inplace=True)
        
        print(f"[{split.upper()}] Loaded {len(self.data)} samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        sequence_encoded = self.tokenizer.encode(row['sequence'])
        return torch.tensor(sequence_encoded, dtype=torch.long), torch.tensor(row['label'], dtype=torch.long)