class AminoAcidTokenizer:
    def __init__(self):
        amino_acids = "ABCDEFGHIKLMNPQRSTUVWXY"
        self.char2id = {"<PAD>": 0, "<UNK>": 1}
        for i, aa in enumerate(amino_acids):
            self.char2id[aa] = i + 2
        
        self.pad_token_id = 0
        self.vocab_size = len(self.char2id)

    def encode(self, sequence_str):
        return [self.char2id.get(char, 1) for char in sequence_str]