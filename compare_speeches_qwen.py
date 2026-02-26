import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
import os
import sys

# Configuration
MODEL_PATH = "/project/jevans/tzhang3/models/Qwen3-Embedding-8B"
# Fallback to HF hub if local path doesn't exist (though user specified local)
# MODEL_PATH = "Qwen/Qwen3-Embedding-8B" 

ORIGINAL_FILE = "speech_policy_issues.csv"
GENERATED_FILE = "speech_generation_comparison.csv"
OUTPUT_FILE = "speech_generation_comparison_qwen.csv"

def main():
    print(f"Current working directory: {os.getcwd()}")
    
    if not os.path.exists(ORIGINAL_FILE):
        print(f"Error: {ORIGINAL_FILE} not found.")
        return
    if not os.path.exists(GENERATED_FILE):
        print(f"Error: {GENERATED_FILE} not found.")
        return
        
    print("Loading data...")
    # Load originals
    try:
        # Load original text. 
        # We assume 'main_speaker' and 'policy_issues' form a unique key or at least match the generation file.
        df_orig = pd.read_csv(ORIGINAL_FILE)
    except Exception as e:
        print(f"Error reading {ORIGINAL_FILE}: {e}")
        return
        
    # Load generated
    try:
        df_gen = pd.read_csv(GENERATED_FILE)
    except Exception as e:
        print(f"Error reading {GENERATED_FILE}: {e}")
        return
        
    print(f"Originals loaded: {len(df_orig)}")
    print(f"Generated loaded: {len(df_gen)}")
    
    # Merge to get original_text aligned with generated rows
    # We join on 'main_speaker' and 'policy_issues'
    print("Merging dataframes...")
    merged_df = pd.merge(
        df_gen, 
        df_orig[['main_speaker', 'policy_issues', 'original_text']], 
        on=['main_speaker', 'policy_issues'], 
        how='left'
    )
    
    print(f"Merged dataframe size: {len(merged_df)}")
    
    # Check for missing originals
    missing_mask = merged_df['original_text'].isna()
    missing_count = missing_mask.sum()
    if missing_count > 0:
        print(f"Warning: {missing_count} rows have no matching original text in {ORIGINAL_FILE}.")
        # Use empty string for missing originals to allow processing, but result will be low similarity
        merged_df.loc[missing_mask, 'original_text'] = ""
    
    # Handle NaN in generated columns if any
    merged_df['raw_generated_speech'] = merged_df['raw_generated_speech'].fillna("")
    merged_df['persona_generated_speech'] = merged_df['persona_generated_speech'].fillna("")
    
    # Check model path
    if not os.path.exists(MODEL_PATH):
        print(f"Warning: Model path {MODEL_PATH} does not exist. Attempting to use path as HuggingFace ID strings if intended...")
    
    # Load model
    print(f"Loading model from {MODEL_PATH}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Try loading with flash attention if possible/available, as per user tip
        # But stick to safe defaults first unless confirmed env supports it
        model = SentenceTransformer(
            MODEL_PATH,
            trust_remote_code=True,
            device=device,
            model_kwargs={"attn_implementation": "flash_attention_2"} if device == "cuda" else {},
            tokenizer_kwargs={"padding_side": "left"}
        )
    except Exception as e:
        print(f"Failed to load with flash_attention_2 or specific kwargs. Retrying with defaults. Error: {e}")
        try:
            model = SentenceTransformer(MODEL_PATH, trust_remote_code=True, device=device)
        except Exception as e2:
            print(f"Failed to load model: {e2}")
            return

    # Prepare lists
    originals = merged_df['original_text'].astype(str).tolist()
    raw_gen = merged_df['raw_generated_speech'].astype(str).tolist()
    persona_gen = merged_df['persona_generated_speech'].astype(str).tolist()
    
    batch_size = 8 # Conservative batch size for 8B model
    
    print("Encoding original speeches...")
    # Using prompt_name=None effectively uses no prompt, treating typical document embedding
    orig_embeddings = model.encode(originals, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True, prompt="Instruct: Given a congressional speech, retrieve the most similar speech\nQuery:")
    
    print("Encoding raw generated speeches...")
    raw_embeddings = model.encode(raw_gen, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True)
    
    print("Encoding persona generated speeches...")
    persona_embeddings = model.encode(persona_gen, batch_size=batch_size, show_progress_bar=True, convert_to_tensor=True)
    
    # Calculate similarities (pairwise)
    print("Computing cosine similarities...")
    
    # torch.nn.functional.cosine_similarity computes element-wise similarity between two tensors
    qwen_raw_similarity = torch.nn.functional.cosine_similarity(orig_embeddings, raw_embeddings).cpu().numpy()
    qwen_persona_similarity = torch.nn.functional.cosine_similarity(orig_embeddings, persona_embeddings).cpu().numpy()
    
    # Add to dataframe
    merged_df['qwen_raw_similarity'] = qwen_raw_similarity
    merged_df['qwen_persona_similarity'] = qwen_persona_similarity
    
    # Save results
    print(f"Saving results to {OUTPUT_FILE}...")
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print("Processing complete.")

if __name__ == "__main__":
    main()
