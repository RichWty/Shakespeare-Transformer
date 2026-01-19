import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

def load_and_split_data(file_path, test_size = .15):
    """
    This function is not splitting each line, so the Model will see the entire character's monologue.
    """
    df = pd.read_csv(file_path)

    df = df.dropna(subset=['PlayerLine', 'Player'])

    grouped_samples = []
    current_player = None
    current_text = []

    for _, row in df.iterrows():
        player = row['Player']
        line = row['PlayerLine']

        if player == current_player:
            current_text.append(line)
        else:
            if current_player is not None :
                grouped_samples.append({
                    "text": " ".join(current_text),
                    "character": current_player
                })
            current_player = player
            current_text = [line]
    
    if current_text:
        grouped_samples.append({"text": " ".join(current_text), "character": current_player})
    train_data, test_data = train_test_split(grouped_samples, test_size=test_size, random_state=42)
    
    return train_data, test_data

class ShakespeareDataset(Dataset):
    def __init__(self, raw_data, tokenizer, max_context=256):
        self.data = raw_data
        self.tokenizer = tokenizer
        self.max_context = max_context

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['text']

        text_ids = self.tokenizer.encode(text)
        
        sos_id = self.tokenizer.token_to_id['<SOS>']
        eos_id = self.tokenizer.token_to_id['<EOS>']
        
        full_ids = [sos_id] + text_ids + [eos_id]

        needed_len = self.max_context + 1     

        if len(full_ids) > needed_len:
            full_ids = full_ids[:needed_len]
        else:
            pad_id = self.tokenizer.token_to_id["<PAD>"]
            num_pads = needed_len - len(full_ids)
            full_ids = full_ids + [pad_id] * num_pads

        input_ids = torch.tensor(full_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(full_ids[1:], dtype=torch.long)

        return input_ids, target_ids
