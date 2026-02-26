import torch
import pandas as pd
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import sys

# Configuration
# Check if local path exists
LOCAL_MODEL_PATH = "/project/jevans/tzhang3/models/Qwen3-Reranker-8B"
if os.path.exists(LOCAL_MODEL_PATH):
    MODEL_PATH = LOCAL_MODEL_PATH
else:
    MODEL_PATH = "Qwen/Qwen3-Reranker-8B"

ORIGINAL_FILE = "speech_policy_issues.csv"
GENERATED_FILE = "speech_generation_comparison.csv"
OUTPUT_FILE = "speech_generation_comparison_qwen_reranker.csv"

MAX_LENGTH = 8192
BATCH_SIZE = 1  # 8B model with 8k context might be heavy, start small.

def format_instruction(instruction, query, doc):
    if instruction is None:
        instruction = 'Given a congressional speech, retrieve the speech with the most similar political stance and arguments.'
    output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
    return output

def process_inputs(pairs, tokenizer, prefix_tokens, suffix_tokens, max_length, device):
    inputs = tokenizer(
        pairs, padding=False, truncation='longest_first',
        return_attention_mask=False, max_length=max_length - len(prefix_tokens) - len(suffix_tokens)
    )
    for i, ele in enumerate(inputs['input_ids']):
        inputs['input_ids'][i] = prefix_tokens + ele + suffix_tokens
    
    # Manually pad using the tokenizer's pad function
    inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    
    # Truncate if somehow exceeded (though truncation should handle it, padding adds length)
    # The snippet had max_length in pad, let's keep it safe
    # inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=max_length) 
    
    for key in inputs:
        inputs[key] = inputs[key].to(device)
    return inputs

@torch.no_grad()
def compute_logits(inputs, model, token_true_id, token_false_id):
    batch_scores = model(**inputs).logits[:, -1, :]
    true_vector = batch_scores[:, token_true_id]
    false_vector = batch_scores[:, token_false_id]
    batch_scores = torch.stack([false_vector, true_vector], dim=1)
    batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
    scores = batch_scores[:, 1].exp().tolist()
    return scores

def main():
    print(f"Current working directory: {os.getcwd()}")
    
    if not os.path.exists(ORIGINAL_FILE):
        print(f"Error: {ORIGINAL_FILE} not found.")
        return
    if not os.path.exists(GENERATED_FILE):
        print(f"Error: {GENERATED_FILE} not found.")
        return
        
    print("Loading data...")
    try:
        df_orig = pd.read_csv(ORIGINAL_FILE)
    except Exception as e:
        print(f"Error reading {ORIGINAL_FILE}: {e}")
        return
        
    try:
        df_gen = pd.read_csv(GENERATED_FILE)
    except Exception as e:
        print(f"Error reading {GENERATED_FILE}: {e}")
        return
        
    print(f"Originals loaded: {len(df_orig)}")
    print(f"Generated loaded: {len(df_gen)}")
    
    print("Merging dataframes...")
    merged_df = pd.merge(
        df_gen, 
        df_orig[['main_speaker', 'policy_issues', 'original_text']], 
        on=['main_speaker', 'policy_issues'], 
        how='left'
    )
    
    # Fill NA
    merged_df['original_text'] = merged_df['original_text'].fillna("")
    merged_df['raw_generated_speech'] = merged_df['raw_generated_speech'].fillna("")
    merged_df['persona_generated_speech'] = merged_df['persona_generated_speech'].fillna("")
    
    # Filter out empty originals if necessary, but we'll score them (they'll score low)
    
    print(f"Loading model from {MODEL_PATH}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side='left', trust_remote_code=True)
    
    # Try flash attention if available
    try:
        print("Attempting to load with flash_attention_2...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32, 
            attn_implementation="flash_attention_2" if device == "cuda" else "eager",
            trust_remote_code=True
        ).to(device).eval()
    except Exception as e:
        print(f"Could not load with flash_attention_2, falling back. Error: {e}")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, 
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            trust_remote_code=True
        ).to(device).eval()

    token_false_id = tokenizer.convert_tokens_to_ids("no")
    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    
    prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
    
    task = 'Given a congressional speech, retrieve the speech with the most similar political stance and arguments.'
    
    def get_scores(queries, documents):
        all_scores = []
        # Process in batches
        for i in tqdm(range(0, len(queries), BATCH_SIZE), desc="Scoring"):
            batch_queries = queries[i:i+BATCH_SIZE]
            batch_docs = documents[i:i+BATCH_SIZE]
            
            pairs = [format_instruction(task, q, d) for q, d in zip(batch_queries, batch_docs)]
            
            inputs = process_inputs(pairs, tokenizer, prefix_tokens, suffix_tokens, MAX_LENGTH, device)
            scores = compute_logits(inputs, model, token_true_id, token_false_id)
            all_scores.extend(scores)
            
            # Clean up memory
            del inputs
            if device == "cuda":
                torch.cuda.empty_cache()
                
        return all_scores

    originals = merged_df['original_text'].astype(str).tolist()
    raw_gen = merged_df['raw_generated_speech'].astype(str).tolist()
    persona_gen = merged_df['persona_generated_speech'].astype(str).tolist()
    
    print("Scoring Raw Generated Speeches...")
    merged_df['qwen_reranker_raw_score'] = get_scores(originals, raw_gen)
    
    print("Scoring Persona Generated Speeches...")
    merged_df['qwen_reranker_persona_score'] = get_scores(originals, persona_gen)
    
    print(f"Saving results to {OUTPUT_FILE}...")
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print("Processing complete.")

if __name__ == "__main__":
    main()
