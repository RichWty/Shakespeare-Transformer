from transformers import GPT2TokenizerFast

class SubwordTokenizerWrapper:
    """
    Wrapper for using GPT2 Tokenizer
    """
    def __init__(self):
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

        special_tokens_dict = {
            'bos_token' : '<SOS>',
            'eos_token' : '<EOS>',
            'pad_token' : '<PAD>',
        }
        self.tokenizer.add_special_tokens(special_tokens_dict)

        self.token_to_id = {
            "<SOS>": self.tokenizer.bos_token_id,
            "<EOS>": self.tokenizer.eos_token_id,
            "<PAD>": self.tokenizer.pad_token_id
        }
    
    @property
    def vocab_size(self):
        return len(self.tokenizer)
    
    def encode(self, text):
        return self.tokenizer.encode(text)
    
    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens = True)

class CharTokenizer:
    def __init__(self, data):
        # Extract all unic char from text
        chars = sorted(list(set(data)))
        
        # Add special tokens
        self.special_tokens = ["<SOS>", "<EOS>", "<PAD>"]
        self.vocab = self.special_tokens + chars
        
        # Mapping creation
        self.token_to_id = {ch: i for i, ch in enumerate(self.vocab)}
        self.id_to_token = {i: ch for i, ch in enumerate(self.vocab)}
        
        self.vocab_size = len(self.vocab)

    def encode(self, text):
        # String -> ID
        return [self.token_to_id[c] for c in text if c in self.token_to_id]

    def decode(self, ids):
        # ID -> String
        tokens = [self.id_to_token[i] for i in ids if i not in [0, 1, 2]] # Exemple si SOS/EOS/PAD sont 0,1,2
        return "".join(tokens)