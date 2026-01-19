import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import math
import importlib
from tqdm import tqdm

# Import centralized configuration
from config import DEVICE, CONFIG_LS as CONFIG # Here you get the Configuration for Large Subword Model


from tokenizer import CharTokenizer, SubwordTokenizerWrapper
from model import TransformerDecoder

# --- 1. DYNAMIC DATASET LOADING ---
# Retrieves the dataset module name from config (defaults to 'dataset_finetuning')
dataset_name = CONFIG.get('dataset_file', 'dataset_finetuning')

dataset_module = importlib.import_module(dataset_name)
load_and_split_data = dataset_module.load_and_split_data
ShakespeareDataset = dataset_module.ShakespeareDataset
print(f"[INFO] Successfully loaded dataset module: {dataset_name}.py")


def train():
    """
    Main training pipeline.
    
    1. Prepares the device (CPU/GPU).
    2. Loads and tokenizes data based on the loaded dataset module.
    3. Initializes the Transformer model.
    4. Loads a checkpoint if specified in CONFIG for fine-tuning.
    5. Executes the training loop with validation and checkpoint saving.
    """
    
    # Enable anomaly detection for easier debugging of gradient issues
    torch.autograd.set_detect_anomaly(True)

    device = DEVICE
    print(f"[INFO] Training on device: {device}")

    os.makedirs("checkpoints", exist_ok=True)

    # --- 2. DATA LOADING ---
    print("[INFO] Loading raw data...")
    data_path = CONFIG.get('data_path', 'data/Shakespeare_data.csv')
    
    if not os.path.exists(data_path):
        print(f"[ERROR] Data file not found at {data_path}")
        exit(1)
        
    train_raw, test_raw = load_and_split_data(data_path)
    print(f"[INFO] Training samples: {len(train_raw)} | Test samples: {len(test_raw)}")

    # --- 3. TOKENIZER INITIALIZATION ---
    print(f"[INFO] Initializing tokenizer ({CONFIG['tokenizer_type']})...")

    if CONFIG['tokenizer_type'] == 'char':
        # For character-level, vocabulary is built from the training text
        full_text = "".join([item['text'] for item in train_raw])
        tokenizer = CharTokenizer(full_text)
    else:
        # For subword-level, we wrap the pre-trained GPT-2 tokenizer
        tokenizer = SubwordTokenizerWrapper()

    vocab_size = tokenizer.vocab_size
    print(f"[INFO] Vocabulary size: {vocab_size}")

    # --- 4. DATASET & DATALOADERS ---
    train_dataset = ShakespeareDataset(train_raw, tokenizer, max_context=CONFIG['context_size'])
    test_dataset = ShakespeareDataset(test_raw, tokenizer, max_context=CONFIG['context_size'])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=True)

    # --- 5. MODEL INITIALIZATION ---
    model = TransformerDecoder(
        vocab_size=vocab_size,
        d_model=CONFIG['d_model'],
        num_heads=CONFIG['num_heads'],
        num_layers=CONFIG['num_layers'],
        d_ff=CONFIG['d_ff'],
        max_context=CONFIG['context_size'],
        dropout=CONFIG['dropout']
    ).to(device)

    # --- 6. CHECKPOINT LOADING (Fine-tuning logic) ---
    start_checkpoint = CONFIG.get('checkpoint_path', None)

    if start_checkpoint and os.path.exists(start_checkpoint):
        print(f"[INFO] Loading checkpoint for fine-tuning: {start_checkpoint}")
        # map_location ensures weights are loaded to the correct device
        model.load_state_dict(torch.load(start_checkpoint, map_location=device))
    else:
        print("[INFO] No checkpoint found or specified. Starting training from scratch.")

    print(f"[INFO] Experiment: {CONFIG['experiment_name']}")
    print(f"[INFO] Model Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    criterion = nn.CrossEntropyLoss()

    # --- 7. TRAINING LOOP ---
    for epoch in range(CONFIG['epochs']):
        model.train()
        total_train_loss = 0
        
        # Progress bar configuration
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}", unit="batch")
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs) # Shape: (Batch, Time, Vocab)

            # Flatten dimensions for CrossEntropyLoss
            B, T, V = logits.shape
            logits = logits.view(B * T, V)
            targets = targets.view(B * T)

            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
            # Update progress bar with current loss
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        # --- VALIDATION ---
        model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                
                B, T, V = logits.shape
                logits = logits.view(B * T, V)
                targets = targets.view(B * T)
                
                loss = criterion(logits, targets)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(test_loader)
        
        # Calculate Perplexity (handle potential overflow)
        try:
            perplexity = math.exp(avg_val_loss)
        except OverflowError:
            perplexity = float('inf')

        # Log epoch results
        print(f"[RESULT] Epoch {epoch+1} Completed | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Perplexity: {perplexity:.2f}")

        # Save Checkpoint
        save_path = f"checkpoints/{CONFIG['experiment_name']}_ep{epoch+1}.pt"
        torch.save(model.state_dict(), save_path)
        print(f"[INFO] Saved checkpoint: {save_path}")

if __name__ == "__main__":
    train()