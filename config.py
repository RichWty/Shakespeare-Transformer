import torch

CONFIG_LC = {
    'experiment_name': 'large_char_model',
    'dataset_file': 'dataset_pretraining', # Or 'dataset_finetuning' if you want to finetune
    'checkpoint_path': 'checkpoints/large_char_model_ep5.pt',

    'batch_size': 32,
    'epochs': 5,
    'lr': 3e-4,
    'context_size': 256,

    # Large Architecture
    'd_model': 512,
    'num_layers': 12,
    'num_heads': 8,
    'd_ff': 512 * 4,
    'dropout': .1,

    'tokenizer_type': 'char'
}

CONFIG_SC = {
    'experiment_name': 'small_char_model',
    'dataset_file': 'dataset_pretraining', # Or 'dataset_finetuning' if you want to finetune
    'checkpoint_path': 'checkpoints/small_char_model_ep5.pt',


    'batch_size': 64,
    'epochs': 5, 
    'lr': 5e-4, 
    'context_size': 256,
    
    # Architecture "Small"
    'd_model': 384,
    'num_layers': 6,
    'num_heads': 6,
    'd_ff': 384 * 4,
    'dropout': 0.1,
    
    'tokenizer_type': 'char'
}

CONFIG_LS = {
    'experiment_name': 'large_subword_model',
    'dataset_file': 'dataset_pretraining', # Or 'dataset_finetuning' if you want to finetune
    'checkpoint_path': 'checkpoints/large_subword_model_ep20.pt',

    'batch_size': 32,
    'epochs': 10,
    'lr': 3e-4,
    'context_size': 256,

    # Architecture "Small"
    'd_model': 512,
    'num_layers': 12,
    'num_heads': 8,
    'd_ff': 512 * 4,
    'dropout': .1,

    'tokenizer_type': 'subword'
}

CONFIG_SS = {
    'experiment_name': 'small_subword_model',
    'dataset_file': 'dataset_pretraining', # Or 'dataset_finetuning' if you want to finetune
    'checkpoint_path': 'checkpoints/small_subword_model_ep5.pt',


    'batch_size': 64,
    'epochs': 5, 
    'lr': 5e-4, 
    'context_size': 256,
    
    # Architecture "Small"
    'd_model': 384,
    'num_layers': 6,
    'num_heads': 6,
    'd_ff': 384 * 4,
    'dropout': 0.1,
    
    'tokenizer_type': 'subword'
}

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'