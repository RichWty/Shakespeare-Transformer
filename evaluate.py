import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import random
import os
from rouge_score import rouge_scorer

from dataset_finetuning import load_and_split_data # Do not depend of previous training : 
from tokenizer import CharTokenizer, SubwordTokenizerWrapper
from model import TransformerDecoder
from config import DEVICE

EXPERIMENTS = {
    'Large_Subword': {
        'type': 'subword', 
        'checkpoint_path': 'checkpoints/large_subword_model_ep20.pt', # This path is an exemple, it may be source for error if you clone the repo
        'd_model': 512, 'num_layers': 12, 'num_heads': 8, 'd_ff': 512*4,
        'context_size': 256, 'dropout': 0.1
    }
}

def generate_text(model, tokenizer, start_text, max_new_tokens=200, temperature = 1., top_k=None):
    """
    Generate text token by token
    Strategy:
    - Argmax: if top_k == None or 1
    - top_k: if top_k > 1
    """
    model.eval()

    if start_text == "":
        current_ids = [tokenizer.token_to_id["<SOS>"]]
    else:
        current_ids = tokenizer.encode(start_text)

    input_tensor =  torch.tensor(current_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    generate_ids = []

    ctx = getattr(model, 'max_context', 256)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = input_tensor if input_tensor.size(1) <= ctx else input_tensor[:, -ctx:]
            
            logits = model(idx_cond)

            logits = logits[:, -1, :] / temperature

            if top_k is not None and top_k > 1:
                v, _ = torch.topk(logits, top_k)
                threshold = v[:, -1].unsqueeze(1)
                logits[logits < threshold] = -float('Inf')
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                        
            if idx_next.item() == tokenizer.token_to_id["<EOS>"]: break

            input_tensor = torch.cat((input_tensor, idx_next), dim=1)
            generate_ids.append(idx_next.item())
    
    return tokenizer.decode(generate_ids)

def evaluate_bleu(model, tokenizer, test_data, num_samples=50):
    """
    Evaluate Offline - Bleu 
    """
    scores = []
    smooth = SmoothingFunction().method1

    random.seed(42)
    samples = random.sample(test_data, min(num_samples, len(test_data)))

    for item in samples:
        full_text = item['text']

        words = full_text.split()
        if len(words) < 6: continue

        prompt_words = words[:5]
        target_words = words[5:]

        prompt_text = ' '.join(prompt_words)
        target_text = ' '.join(target_words)

        generated_text = generate_text(model, tokenizer, prompt_text, max_new_tokens=100, top_k=1)

        ref = [list(target_text)]
        hyp = list(generated_text)

        score = sentence_bleu(ref, hyp, smoothing_function=smooth)
        scores.append(score)
    
    avg_bleu = sum(scores) / len(scores) if scores else 0
    print(f'Average BLEU score: {avg_bleu:.4f}')
    return avg_bleu

def evaluate_rouge(model, tokenizer, test_data, num_samples=50):
    """
    Evaluate Offline - rouge 
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    fmeasure_scores = []

    random.seed(42) 
    samples = random.sample(test_data, min(num_samples, len(test_data)))

    for item in samples:
        full_text = item['text']
        words = full_text.split()
        if len(words) < 5: continue
        
        prompt_words = words[:5]
        target_words = words[5:]
        
        prompt_text = " ".join(prompt_words)
        target_text = " ".join(target_words)

        gen_text = generate_text(model, tokenizer, prompt_text, max_new_tokens=50, top_k=1)

        scores = scorer.score(target_text, gen_text)

        fmeasure_scores.append(scores['rougeL'].fmeasure)
    avg_rouge = sum(fmeasure_scores) / len(fmeasure_scores) if fmeasure_scores else 0
    print(f"Average ROUGE-L Score: {avg_rouge:.4f}")
    return avg_rouge

def load_model_and_tokenizer(exp_name, config, train_raw_text):
    print(f"\n--- Loading of {exp_name} ({config['type']}) ---")

    if config['type'] == 'char':
        tokenizer = CharTokenizer(train_raw_text)
    else:
        tokenizer = SubwordTokenizerWrapper()
    
    print(f"Vocab Size; {tokenizer.vocab_size}")

    model = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        d_ff=config['d_ff'],
        max_context=config['context_size'],
        dropout=config['dropout']
    ).to(DEVICE)
    
    if os.path.exists(config['checkpoint_path']):
        model.load_state_dict(torch.load(config['checkpoint_path'], map_location=DEVICE))
        print("Weights loaded.")
    else:
        print(f"WARNING: File {config['checkpoint_path']} doesn't exist.")
        return None, None

    return model, tokenizer
        

def main():
    train_raw, test_raw = load_and_split_data("data/Shakespeare_data.csv")
    full_train_text = ''.join([item['text'] for item in train_raw])

    prompts = [
            "To be, or not to be, that is the",                                 # Classical completion (Memory)
            "ROMEO: ",                                                          # Theatral structure (Coherence)
            "KING: What is the cause of this sudden ",                          # Big speach (Keeping track of Context)
            "ROMEO: Greetings Hamlet, how art thou this fine morning?\nHAMLET:" # Romeo x Hamlet
        ]
    results = {}

    for name, config in EXPERIMENTS.items():
        model, tokenizer = load_model_and_tokenizer(name, config, full_train_text)

        if model is None: continue

        results[name] = {'generations' : []}

        print(f"Evaluating {name}...")

        print("\n" + "="*30)
        print(">> GENERATION QUALITATIV & BONUS")
        print('=' * 30)
        for prompt in prompts:
            print(f"\n  PROMPT: '{prompt}'")
            print('-'*20)

            try : 
                output_text = generate_text(model, tokenizer, prompt, top_k=10, temperature=1)

                results[name]['generations'].append((prompt, output_text))

                print(f"[{name}]:\n{output_text.strip()}\n")
            except Exception as e:
                print(f"Error on {name} : {e}")
        print("\n>>> END GENERATION")

        
        print(f"  > Computing BLEU...")
        bleu = evaluate_bleu(model, tokenizer, test_raw, num_samples=30)
        results[name]['bleu'] = bleu
        print(f"  BLEU Score: {bleu:.4f}")

        print(f"  > Computing ROUGE...")
        rouge = evaluate_rouge(model, tokenizer, test_raw, num_samples=30)
        results[name]['rouge'] = rouge
        print(f"  ROUGE-L Score: {rouge:.4f}")


    print("\n" + "="*30)
    print("SUMUP COMPARISON")
    print("="*30)
    for name, data in results.items():
        print(f"Model: {name}")
        print(f"  BLEU: {data['bleu']:.4f}")
        print(f"  ROUGE: {data.get('rouge', 0):.4f}")
        print("  Instance of output ('To be or not to be'):")
        
        if data['generations']:
            print(f"   -> {data['generations'][0][1]}")
        print("-" * 20)
    
    

if __name__ == '__main__':
    main()