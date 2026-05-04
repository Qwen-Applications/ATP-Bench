import json
import requests
import traceback
import base64
import os
import mimetypes
import time
from typing import List, Dict, Tuple, Optional
import re

def extract_json_from_text(text: str) -> Optional[Dict]:
    if not text: return None
    text = re.sub(r'```json\s*|```\s*', '', text).strip()
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if not match: return None
    
    json_candidate = match.group(1)
    json_candidate = re.sub(r',\s*([\]}])', r'\1', json_candidate)
    
    try:
        return json.loads(json_candidate, strict=False)
    except json.JSONDecodeError:
        try:
            fixed_py = json_candidate.replace("True", "true").replace("False", "false").replace("None", "null")
            return json.loads(fixed_py, strict=False)
        except:
            return None

def encode_image(path_or_url: str) -> str:
    try:
        if path_or_url.startswith(('http://', 'https://')):
            response = requests.get(path_or_url, timeout=15)
            if response.status_code == 200:
                binary_data = response.content
                mime_type = response.headers.get('Content-Type', 'image/jpeg')
            else:
                return ""
        else:
            if not os.path.exists(path_or_url):
                return ""
            with open(path_or_url, "rb") as f:
                binary_data = f.read()
            mime_type, _ = mimetypes.guess_type(path_or_url)
            if not mime_type: mime_type = "image/jpeg"
        base64_data = base64.b64encode(binary_data).decode('utf-8')
        return f"data:{mime_type};base64,{base64_data}"
    except Exception:
        return ""

def request_gpt(prompt: List, params: Dict = {}, model="gpt-4o", max_retries: int = 3) -> Tuple[Optional[str], Dict]:

    url = "your-openai-endpoint"
    
    headers = {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer your-openai-api-key-here'
    }
    
    payload_dict = {
        "model": model,
        "messages": prompt, 
        **params
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload_dict, timeout=90)
            
            if response.status_code != 200:
                print(f"Attempt {attempt + 1} failed: Status Code {response.status_code}, Response: {response.text}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                else:
                    return None, {"error": "Max retries reached", "status_code": response.status_code}

            response_dict = response.json()
            
            if "choices" in response_dict and len(response_dict['choices']) > 0:
                content = response_dict['choices'][0]['message']['content']
                return content, response_dict
            else:
                print(f"Attempt {attempt + 1} failed: Unexpected response structure.")
                
        except (requests.exceptions.RequestException, Exception) as e:
            print(f"Attempt {attempt + 1} encountered an error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print("Max retries reached. Giving up.")
                
    return None, {}

def request_gemini(
    model: str, 
    prompt_parts: List[Dict], 
    system_instruction: str = None,
    is_json_mode: bool = False,
    max_retries: int = 3
) -> Tuple[Optional[str], Dict]:

    api_key = "YOUR_GEMINI_API_KEY_HERE"
    url = "your-gemini-endpoint"
    
    headers = {
        'Content-Type': 'application/json'
    }

    generation_config = {
        "temperature": 1.0,
        "maxOutputTokens": 8192,
    }
    
    if "thinking" in model.lower():
        generation_config["thinking_config"] = {
            "include_thoughts": True,
            "include_thoughts_in_response": False,
        }

    if is_json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": prompt_parts
            }
        ],
        "generationConfig": generation_config
    }

    if system_instruction:
        payload["system_instruction"] = {
            "parts": [{"text": system_instruction}]
        }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            
            if response.status_code != 200:
                print(f"Attempt {attempt+1} failed: {response.status_code}, {response.text}")
                time.sleep(2 ** attempt)
                continue

            res_json = response.json()
            
            if "candidates" in res_json and len(res_json["candidates"]) > 0:
                candidate = res_json["candidates"][0]
                if "content" in candidate and "parts" in candidate["content"]:
                    text_response = candidate["content"]["parts"][0].get("text")
                    return text_response, res_json
            
            print(f"Attempt {attempt+1} failed: Unexpected response structure or Safety Filter triggered.")
            
        except Exception as e:
            print(f"Attempt {attempt+1} error: {e}")
            time.sleep(2 ** attempt)

    return None, {}

def test_api_connection():
    print("=== Starting GPT API Connection Test ===")
    
    # 1. Prepare System Instructions
    # We instruct the model to return JSON to test the extraction logic
    system_instruction = (
        "You are an expert multimodal AI assistant. "
        "For this test, your goal is to verify the API connection. "
        "Regardless of the input, you MUST respond with a valid JSON object: "
        '{"status": "success", "model_identity": "your_model_name", "timestamp": "current_time"}'
    )

    # 2. Prepare Messages
    messages = [
        {
            "role": "system", 
            "content": system_instruction
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text", 
                    "text": "Please perform a system connectivity check."
                }
            ]
        }
    ]
    
    print("Sending request to API...")
    start_time = time.time()
    
    # 3. Execute Request
    # Using params to enforce JSON mode if the model supports it
    res_text, full_response = request_gpt(
        prompt=messages, 
        model="gpt-4o", 
        params={"response_format": {"type": "json_object"}}
    )
    
    duration = time.time() - start_time
    
    # 4. Check Results
    if res_text:
        print(f"\n[SUCCESS] Request completed in: {duration:.2f} seconds")
        print(f"--- Raw Response Content ---")
        print(res_text)
        print(f"----------------------------")
        
        # 5. Test JSON Extraction Utility
        try:
            # Assuming extract_json_from_text is a utility that strips markdown and loads JSON
            parsed_json = extract_json_from_text(res_text)
            
            if parsed_json and isinstance(parsed_json, dict):
                print(f"[SUCCESS] JSON Extraction Result: {parsed_json}")
                
                if parsed_json.get("status") == "success":
                    print("\nAPI Connectivity: VERIFIED")
                    print("SON Extraction: VERIFIED")
                    print("\nAll functional tests passed!")
                else:
                    print("\nAPI responded, but 'status' field is missing or incorrect.")
            else:
                print("\nResponse received, but 'extract_json_from_text' returned empty or non-dict.")
        except Exception as e:
            print(f"\nError during JSON parsing: {e}")
            
    else:
        print(f"\n[FAILED] No valid response received from API.")
        print(f"Full Error/Debug Info: {json.dumps(full_response, indent=2)}")

if __name__ == "__main__":
    test_api_connection()