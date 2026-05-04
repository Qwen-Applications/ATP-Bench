import json
import os
import sys
import argparse
from typing import List, Dict, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.utils import request_gpt, request_gemini, encode_image

DEFAULT_CONFIG = {
    "base_dir": "", 
    "model_name": "gemini-3-pro",
    "input_path": "data/data.jsonl",
    "output_dir": "results/", 
    "prompt_file": "inference/prompt.txt",
    "max_workers": 20,
    "max_retries": 5
}

def get_abs_path(path: str, base_dir: str) -> str:
    if not path: return ""
    if path.startswith(('http://', 'https://')): return path
    if os.path.isabs(path): return path
    return os.path.normpath(os.path.join(base_dir, path))

def get_processed_ids(path: str) -> Set[str]:
    ids = set()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if "trace_id" in d: ids.add(str(d["trace_id"]))
                except: continue
    return ids

def prepare_input_data(item: Dict, model: str, base_dir: str) -> List:
    is_gemini = model.lower().startswith("gemini")
    parts = []

    def get_mime_and_data(b64_uri):
        if "," in b64_uri:
            pure_b64 = b64_uri.split(",")[1]
            mime = b64_uri.split(";")[0].split(":")[1]
        else:
            pure_b64 = b64_uri
            mime = "image/jpeg"
        return mime, pure_b64

    query_text = item.get("query", "")
    parts.append({"text": f"User Query: {query_text}\n"})
    
    query_img_rel_path = item.get("query_image") or item.get("image_query", "")
    if query_img_rel_path:
        abs_img_path = get_abs_path(query_img_rel_path, base_dir)
        b64_uri = encode_image(abs_img_path)
        if b64_uri:
            parts.append({"text": "QUERY_IMG#1:"})
            if is_gemini:
                mime, data = get_mime_and_data(b64_uri)
                parts.append({"inlineData": {"mimeType": mime, "data": data}})
            else:
                parts.append({"type": "image_url", "image_url": {"url": b64_uri}})

    docs = item.get("doc", [])
    raw_images_nested = item.get("images", [])

    for doc_idx, doc_content in enumerate(docs):
        parts.append({"text": f"\nDocument {doc_idx+1}:\n{doc_content}\n"})
        
        if doc_idx < len(raw_images_nested) and isinstance(raw_images_nested[doc_idx], list):
            for img_idx, img_rel_path in enumerate(raw_images_nested[doc_idx]):
                img_id = f"IMG#{doc_idx+1}-{img_idx+1}"
                abs_doc_img_path = get_abs_path(img_rel_path, base_dir)
                b64_uri = encode_image(abs_doc_img_path)
                
                if b64_uri:
                    parts.append({"text": f"{img_id}:"})
                    if is_gemini:
                        mime, data = get_mime_and_data(b64_uri)
                        parts.append({"inlineData": {"mimeType": mime, "data": data}})
                    else:
                        parts.append({"type": "image_url", "image_url": {"url": b64_uri}})

    if is_gemini:
        return parts
    else:
        return [{"role": "user", "content": [p if 'type' in p else {"type":"text", "text": p['text']} for p in parts]}]

def worker(item, args, system_prompt):
    try:
        prompt_data = prepare_input_data(item, args.model, args.base_dir)
        if not prompt_data: return None
        
        res_text = None
        if args.model.lower().startswith("gemini"):
            res_text, _ = request_gemini(model=args.model, prompt_parts=prompt_data, system_instruction=system_prompt, is_json_mode=False)
        else:
            messages = [{"role": "system", "content": system_prompt}] + prompt_data if system_prompt else prompt_data
            res_text, _ = request_gpt(prompt=messages, model=args.model, params={"max_tokens": 4096}, max_retries=args.retries)

        if res_text:
            item["answer"] = res_text
            return item
    except Exception as e:
        sys.stderr.write(f"Worker Error for {item.get('trace_id')}: {str(e)}\n")
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default=DEFAULT_CONFIG["base_dir"])
    parser.add_argument("--model", type=str, default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--input", type=str, default=DEFAULT_CONFIG["input_path"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--prompt", type=str, default=DEFAULT_CONFIG["prompt_file"])
    parser.add_argument("--workers", type=int, default=DEFAULT_CONFIG["max_workers"])
    parser.add_argument("--retries", type=int, default=DEFAULT_CONFIG["max_retries"])
    args = parser.parse_args()

    base = os.path.abspath(args.base_dir)
    args.base_dir = base
    input_abs = get_abs_path(args.input, base)
    prompt_abs = get_abs_path(args.prompt, base)
    output_dir_abs = get_abs_path(args.output_dir, base)

    safe_model_name = args.model.replace("/", "_")
    output_file_path = os.path.join(output_dir_abs, f"{safe_model_name}.jsonl")
    os.makedirs(output_dir_abs, exist_ok=True)

    system_prompt = ""
    if os.path.exists(prompt_abs):
        with open(prompt_abs, "r", encoding="utf-8") as f:
            system_prompt = f.read().strip()

    processed_ids = get_processed_ids(output_file_path)
    
    tasks = []
    if not os.path.exists(input_abs):
        print(f"Error: Input file not found at {input_abs}")
        return

    with open(input_abs, "r", encoding="utf-8") as f:
        for line in f:
            try:
                it = json.loads(line)
                tid = str(it.get("trace_id"))
                if tid not in processed_ids:
                    tasks.append(it)
            except: continue

    print(f"--- Task Start ---")
    print(f"Base Directory: {base}")
    print(f"Model: {args.model}")
    print(f"Tasks to process: {len(tasks)}")
    print(f"Output File: {output_file_path}")

    if not tasks:
        print("No new data to process.")
        return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(worker, it, args, system_prompt): it for it in tasks}
        with open(output_file_path, "a", encoding="utf-8") as f_out:
            for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing"):
                result = future.result()
                if result:
                    f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f_out.flush()

if __name__ == "__main__":
    main()
