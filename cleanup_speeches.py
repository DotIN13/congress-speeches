import os
import re
import json
from bs4 import BeautifulSoup

SOURCE_DIR = "senate_speeches"
OUTPUT_FILE = "senate_speeches.json"

def is_procedural(text):
    text_lower = text.lower().strip()
    
    # Remove common address to chair to check the start of the actual sentence
    prefixes = ["mr. president,", "madam president,", "mr. speaker,", "madam speaker,"]
    clean_start = text_lower
    for p in prefixes:
        if clean_start.startswith(p):
            clean_start = clean_start[len(p):].strip()
            
    # Procedural phrases that might start a speech or constitute the whole speech
    procedural_starts = [
        "i ask unanimous consent",
        "i move",
        "i yield",
        "i suggest the absence of a quorum",
        "under the previous order",
        "clerk will call the roll",
        "motion to reconsider",
        "quorum call",
    ]
    
    for start in procedural_starts:
        if clean_start.startswith(start):
            return True

    # Check for short procedural recognitions or purely administrative text
    # A generous lower bound: most substantive speeches are longer than 50 words.
    words = text.split()
    if len(words) < 50:
        # Check for specific procedural keywords if the text is short
        procedural_keywords = [
            "quorum", "adjourn", "recess", "clerk", "rollcall", "yeas and nays",
            "nomination", "committee", "authorize", "waive", "table", "postpone"
        ]
        if any(kw in text_lower for kw in procedural_keywords):
            return True
        
        # Also check if it's just "I yield the floor" or similar
        if "yield" in text_lower and "floor" in text_lower:
            return True

    return False

def parse_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None

    soup = BeautifulSoup(content, 'html.parser')
    pre_tag = soup.find('pre')
    
    if not pre_tag:
        return None

    text_content = pre_tag.get_text()

    if len(text_content.strip()) < 1000:
        return None
    
    lines = text_content.splitlines()
    cleaned_lines = []
    
    # Skip metadata lines
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        if line_stripped.startswith('[') and line_stripped.endswith(']'):
            continue
        if line_stripped == '____________________':
            continue
        # Skip URL lines often at the top
        if "From the Congressional Record Online" in line:
            continue
            
        cleaned_lines.append(line_stripped)
        
    if not cleaned_lines:
        return None

    # Find the start of the speech by looking for the speaker pattern in the lines
    speaker_regex = re.compile(r'^(Mr\.|Ms\.|Mrs\.|The)\s+([A-Z\s\-]+)\.')
    
    start_index = -1
    speaker_name = None
    
    for i, line in enumerate(cleaned_lines):
        match = speaker_regex.match(line)
        if match:
            # We found the speaker line
            # Reconstruct the name fully including title for the record, or just the name?
            # User wants "main speaker". usually "Mr. SCHUMER".
            speaker_name = f"{match.group(1)} {match.group(2).strip()}"
            start_index = i
            # Also need to remove the speaker decl from the text of this line
            # The regex matched the start.
            
            # Remove the matched part from the line
            # match.end() gives the index where the match ends (including the dot)
            cleaned_lines[i] = line[match.end():].strip()
            break
            
    if start_index == -1:
        # No speaker found
        return None
        
    # Check if speaker is excluded (Presiding Officer)
    procedural_speakers = ["PRESIDING OFFICER", "CLERK", "VICE PRESIDENT", "PRESIDENT PRO TEMPORE", "CHAPLAIN", "ACTING PRESIDENT"]
    if any(ps in speaker_name for ps in procedural_speakers):
        return None
        
    # Extract main text: combine the current line (minus speaker) and subsequent lines
    text_lines = cleaned_lines[start_index:]
    main_text = " ".join(text_lines).strip()
    
    if not main_text:
        return None
        
    if is_procedural(main_text):
        return None
        
    return {
        "main_speaker": speaker_name,
        "main_text": main_text
    }

def main():
    if not os.path.exists(SOURCE_DIR):
        print(f"Directory {SOURCE_DIR} not found.")
        return

    results = []
    files = sorted([f for f in os.listdir(SOURCE_DIR) if f.endswith('.txt')])
    
    print(f"Processing {len(files)} files in {SOURCE_DIR}...")
    
    for filename in files:
        filepath = os.path.join(SOURCE_DIR, filename)
        result = parse_file(filepath)
        if result:
            results.append(result)
            
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
        
    print(f"Done. Processed {len(files)} files. Saved {len(results)} non-procedural speeches to {OUTPUT_FILE}.")

if __name__ == "__main__":
    main()
