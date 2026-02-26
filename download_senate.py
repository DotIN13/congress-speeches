import requests
import json
import os
import time
from datetime import datetime, timedelta
from urllib.parse import urlparse, parse_qs

# CONFIGURATION
# ---------------------------------------------------------
API_KEY = os.environ.get('GOVINFO_API_KEY')  # Replace with your actual key
START_DATE = '2026-02-01'      # Format: YYYY-MM-DD
END_DATE = '2026-02-05'        # Format: YYYY-MM-DD
OUTPUT_DIR = 'senate_speeches' # Folder to save text files
# ---------------------------------------------------------

BASE_URL = "https://api.govinfo.gov"

def get_senate_records(start_date, end_date, api_key):
    """
    Paginate through the GovInfo 'packages' endpoint to find
    Congressional Record (CREC) granules for the date range.
    """
    records = []
    
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    current_dt = start_dt
    
    print(f"[*] Searching for records from {start_date} to {end_date}...")

    while current_dt <= end_dt:
        date_str = current_dt.strftime("%Y-%m-%d")
        package_id = f"CREC-{date_str}"
        
        print(f"[*] Checking package: {package_id}")
        
        offset_mark = "*"
        
        while True:
            # Construct URL
            url = f"{BASE_URL}/packages/{package_id}/granules"
            
            params = {
                'api_key': api_key,
                'offsetMark': offset_mark,
                'pageSize': 100,
                'granuleClass': 'SENATE'
            }

            try:
                response = requests.get(url, params=params)
                
                if response.status_code == 404:
                    print(f"    - No package found for {date_str} (404).")
                    break
                
                response.raise_for_status()
                data = response.json()
            except requests.exceptions.RequestException as e:
                print(f"[!] Error fetching data for {package_id}: {e}")
                break

            granules = data.get('granules', [])
            print(f"    - Found {len(granules)} granules (offset: {offset_mark}).")
            
            for granule in granules:
                # The new API endpoint returns 'granuleId', 'title', 'granuleClass', 'granuleLink' (summary)
                # We need to resolve the download link later.
                
                granule_id = granule.get('granuleId')
                title = granule.get('title', 'Untitled')
                summary_link = granule.get('granuleLink')
                
                if granule_id:
                    records.append({
                        'id': granule_id,
                        'title': title,
                        'date': date_str,
                        'summary_url': summary_link
                    })

            # Handle Pagination
            next_page_url = data.get('nextPage')
            
            if next_page_url and "offsetMark=" in next_page_url:
                # Extract offsetMark from the next_page URL
                parsed = urlparse(next_page_url)
                qs = parse_qs(parsed.query)
                offset_mark = qs.get('offsetMark', [None])[0]
                
                if not offset_mark:
                    break
            else:
                break
                
        # Next day
        current_dt += timedelta(days=1)

    print(f"[*] Found {len(records)} Senate records total.")
    return records

def download_speeches(records, output_dir, api_key):
    """
    Downloads the text content for the found records.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"[*] Downloading content to '{output_dir}/'...")

    for i, record in enumerate(records):
        file_name = f"{record['id']}.txt"
        file_path = os.path.join(output_dir, file_name)
        
        # Skip if already exists
        if os.path.exists(file_path):
            continue

        try:
            # Resolve download URL if not present
            download_url = record.get('url')
            if not download_url and record.get('summary_url'):
                # Fetch summary to find the text link
                # summary_url is usually an API link so needs api_key
                s_url = f"{record['summary_url']}?api_key={api_key}"
                r_sum = requests.get(s_url)
                if r_sum.status_code == 200:
                    summary_data = r_sum.json()
                    download_url = summary_data.get('download', {}).get('txtLink')
            
            if not download_url:
                print(f"[!] No text download link for {record['id']}")
                continue

            # The download link requires the API key appended
            final_url = f"{download_url}?api_key={api_key}"
            r = requests.get(final_url)
            r.raise_for_status()
            
            # Write content
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"Title: {record['title']}\n")
                f.write(f"Date: {record['date']}\n")
                f.write(f"ID: {record['id']}\n")
                f.write("-" * 40 + "\n\n")
                f.write(r.text)
                
            print(f"[{i+1}/{len(records)}] Saved: {record['title'][:30]}...")
            
            # Be nice to the server
            time.sleep(0.5)
            
        except Exception as e:
            print(f"[!] Failed to download {record['id']}: {e}")

if __name__ == "__main__":
    if API_KEY == 'YOUR_API_KEY_HERE':
        print("Please edit the script to include your GovInfo API Key.")
    else:
        # 1. Get the list of speeches
        senate_data = get_senate_records(START_DATE, END_DATE, API_KEY)
        
        # 2. Download the text files
        if senate_data:
            download_speeches(senate_data, OUTPUT_DIR, API_KEY)
            print("[*] Done.")
        else:
            print("[*] No records found for this date range.")