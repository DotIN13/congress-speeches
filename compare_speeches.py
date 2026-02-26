import csv
import os
import difflib
import concurrent.futures
from openai import OpenAI
import time

# Configuration
INPUT_FILE = "speech_policy_issues.csv"
OUTPUT_FILE = "speech_generation_comparison.csv"
MODEL = "gpt-4o"
MAX_WORKERS = 5  # Adjust based on your API rate limits

def generate_speech(client, prompt, system_prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Write a congress speech using the following prompt as context:\n\n{prompt}"}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating speech: {e}")
        return ""

def calculate_similarity(text1, text2):
    matcher = difflib.SequenceMatcher(None, text1, text2)
    return matcher.ratio()

def process_speech(row, api_key):
    """
    Process a single speech row: generate raw & persona speeches, verify similarity.
    Returns a dictionary of results.
    """
    client = OpenAI(api_key=api_key)
    
    speaker = row['main_speaker']
    policy_issues = row['policy_issues']
    original_text = row['original_text']
    
    # 1. Raw Generation
    raw_system_prompt = "It is 2025. You are an expert speechwriter for a United States Senator. Write a floor speech based on the provided prompt context. The tone should be formal, persuasive, and appropriate for the Senate floor. The content should be enriched with relevant incidents and recent developments. Do not preface the speech, just write the speech content."
    raw_speech = generate_speech(client, policy_issues, raw_system_prompt)
    
    # 2. Persona Generation
    persona_system_prompt = f"It is 2025. You are United States Senator {speaker}. Write a floor speech based on the provided prompt context. The tone should be formal, persuasive, and reflective of your typical speaking style and political positions. The content should be enriched with relevant incidents and recent developments. Do not preface the speech, just write the speech content."
    persona_speech = generate_speech(client, policy_issues, persona_system_prompt)
    
    # Compare
    raw_sim = calculate_similarity(raw_speech, original_text)
    persona_sim = calculate_similarity(persona_speech, original_text)
    
    return {
        'main_speaker': speaker,
        'policy_issues': policy_issues, 
        'original_text_length': len(original_text),
        'raw_generated_length': len(raw_speech),
        'raw_similarity': raw_sim,
        'persona_generated_length': len(persona_speech),
        'persona_similarity': persona_sim,
        'raw_generated_speech': raw_speech,
        'persona_generated_speech': persona_speech
    }

def main():
    # Initialize OpenAI API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        return
    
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
    
    # Prepare output file
    fieldnames = [
        'main_speaker', 
        'policy_issues', 
        'original_text_length',
        'raw_generated_length',
        'raw_similarity',
        'persona_generated_length',
        'persona_similarity',
        'raw_generated_speech',
        'persona_generated_speech'
    ]
    
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # Use ThreadPoolExecutor for parallel processing
        # We use threads because this is I/O bound (waiting for API responses)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Create a list of future objects
            future_to_index = {
                executor.submit(process_speech, row, api_key): i 
                for i, row in enumerate(speeches_data)
            }
            
            completed_count = 0
            for future in concurrent.futures.as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    data = future.result()
                    writer.writerow(data)
                    csvfile.flush() # Flush after each write to save progress
                    
                    completed_count += 1
                    print(f"[{completed_count}/{len(speeches_data)}] Completed speech for {data['main_speaker']}")
                    
                except Exception as exc:
                    print(f"Speech {index} generated an exception: {exc}")

    print(f"Processing complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
