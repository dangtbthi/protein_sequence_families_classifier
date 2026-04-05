import torch
import torch.nn as nn

class charRNN(nn.Module):
    def __init__(self, vocab_size, input_size, hidden_size, output_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, input_size, padding_idx=0)
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: [batch, seq_len]
        x = self.embedding(x) # [batch, seq_len, input_size]
        out, _ = self.rnn(x)  # out shape: [batch, seq_len, hidden_size]
        
        # Global Average Pooling qua chiều dài chuỗi để lấy đại diện protein
        out = torch.mean(out, dim=1) 
        return self.fc(out)