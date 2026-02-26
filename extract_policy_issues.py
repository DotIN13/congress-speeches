import json
import csv
import os
from openai import OpenAI

# Configuration
INPUT_FILE = "senate_speeches.json"
OUTPUT_FILE = "speech_policy_issues.csv"
MODEL = "gpt-5.2"  # Or "gpt-4", "gpt-3.5-turbo"

def process_speeches():
    # Load speeches
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            speeches = json.load(f)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found.")
        return

    # Initialize OpenAI client
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        print("Please export your API key: export OPENAI_API_KEY='your-key-here'")
        return

    client = OpenAI(api_key=api_key)

    print(f"Starting processing of {len(speeches)} speeches...")

    # Open CSV file for writing
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['main_speaker', 'policy_issues', 'original_text']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, speech in enumerate(speeches):
            text = speech.get('main_text', '')
            speaker = speech.get('main_speaker', 'Unknown')

            if not text:
                continue

            # Construct the prompt
            prompt = f"{text}\n\nextract bullet points of policy issues under debate from this speech, each of the bullet point should capture the non-binary policy issue at hand"

            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant skilled at policy analysis."},
                        {"role": "user", "content": prompt}
                    ],
                )

                extracted_issues = response.choices[0].message.content.strip()

                writer.writerow({
                    'main_speaker': speaker,
                    'policy_issues': extracted_issues,
                    'original_text': text
                })

                # Print progress
                print(f"Processed speech {i + 1}/{len(speeches)} (Speaker: {speaker})")

            except Exception as e:
                print(f"Error processing speech {i + 1}: {e}")
                # You might want to retry or log the error to the CSV in a real scenario
                continue

    print(f"Processing complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    process_speeches()
