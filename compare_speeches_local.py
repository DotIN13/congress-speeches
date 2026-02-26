import csv
import os
import difflib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc

# Configuration
INPUT_FILE = "speech_policy_issues.csv"
MODELS = {
    "Llama-3.1-8B-Instruct": "/project/jevans/tzhang3/models/Llama-3.1-8B-Instruct/",
    "Llama-2-7b-chat-hf": "/project/jevans/tzhang3/models/Llama-2-7b-chat-hf/",
    "Qwen2.5-7B-Instruct": "/project/jevans/tzhang3/models/Qwen2.5-7B-Instruct/",
}

def generate_speech(model, tokenizer, prompt, system_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Write a congress speech using the following prompt as context:\n\n{prompt}"}
    ]
    
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=8192,
                do_sample=True,
                temperature=0.7
            )
        
        # Extract only the newly generated tokens
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    except Exception as e:
        print(f"Error generating speech: {e}")
        return ""

def calculate_similarity(text1, text2):
    matcher = difflib.SequenceMatcher(None, text1, text2)
    return matcher.ratio()

def process_speeches_for_model(model_name, model_path, speeches_data):
    print(f"Loading model: {model_name} from {model_path}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.float16, 
            device_map="auto"
        )
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        return

    output_filename = f"speech_generation_comparison_{model_name.replace('-', '_').lower()}.csv"
    print(f"Processing {len(speeches_data)} speeches for {model_name}. Output: {output_filename}")
    
    fieldnames = [
        'main_speaker', 
        'policy_issues', 
        'original_text_length',
        'raw_generated_length',
        'raw_similarity',
        'persona_generated_length',
        'persona_similarity',
        'original_text',
        'raw_generated_speech',
        'persona_generated_speech'
    ]
    
    # Check if we should resume (simple check if file exists)
    # For now, we'll just overwrite or append? Overwrite is safer for a clean run.
    # Note: If you want to resume, logic would need to be added.
    
    with open(output_filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for i, row in enumerate(speeches_data):
            print(f"[{model_name}] Processing speech {i+1}/{len(speeches_data)}")
            
            speaker = row['main_speaker']
            policy_issues = row['policy_issues']
            original_text = row['original_text']
            
            # 1. Raw Generation
            raw_system_prompt = "It is 2025. You are an expert speechwriter for a United States Senator. Write a floor speech based on the provided prompt context. The tone should be formal, persuasive, and appropriate for the Senate floor. The content should be enriched with relevant incidents and recent developments. Do not preface the speech, just write the speech content."
            raw_speech = generate_speech(model, tokenizer, policy_issues, raw_system_prompt)
            
            # 2. Persona Generation
            persona_system_prompt = f"It is 2025. You are United States Senator {speaker}. Write a floor speech based on the provided prompt context. The tone should be formal, persuasive, and reflective of your typical speaking style and political positions. The content should be enriched with relevant incidents and recent developments. Do not preface the speech, just write the speech content."
            persona_speech = generate_speech(model, tokenizer, policy_issues, persona_system_prompt)
            
            # Compare
            raw_sim = calculate_similarity(raw_speech, original_text)
            persona_sim = calculate_similarity(persona_speech, original_text)
            
            writer.writerow({
                'main_speaker': speaker,
                'policy_issues': policy_issues, 
                'original_text_length': len(original_text),
                'raw_generated_length': len(raw_speech),
                'raw_similarity': raw_sim,
                'persona_generated_length': len(persona_speech),
                'persona_similarity': persona_sim,
                'original_text': original_text,
                'raw_generated_speech': raw_speech,
                'persona_generated_speech': persona_speech
            })
            csvfile.flush() # Ensure data is written
            
    # Cleanup memory
    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    print(f"Finished {model_name}. Memory cleared.")

def main():
    # Read input CSV
    speeches_data = []
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            speeches_data = list(reader)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"Found {len(speeches_data)} speeches to process.")

    for model_name, model_path in MODELS.items():
        process_speeches_for_model(model_name, model_path, speeches_data)

if __name__ == "__main__":
    main()
