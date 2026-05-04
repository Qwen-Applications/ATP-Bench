import json
import os
import sys
import argparse
import torch
import math
import multiprocessing as mp
from typing import List, Dict, Optional, Set, Tuple
from PIL import Image
from tqdm import tqdm

try:
    from transformers import MllamaForConditionalGeneration, AutoProcessor
except ImportError:
    pass

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

DEFAULT_CONFIG = {
    "base_dir": "",
    # Model path is treated as an absolute path directly
    "model_path": "Abs_path_to_your_llama_3.2_model",
    "input_path": "data/data.jsonl",
    "output_dir": "results/", 
    "prompt_file": "inference/prompt.txt",
    "max_new_tokens": 2048,
    "max_input_tokens": 16384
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

def prepare_llama_input(item: Dict, base_dir: str, system_prompt: str) -> Tuple[List[Dict], List[Image.Image]]:
    images_list = [] 
    content_parts = [] 
    text_buffer = ""

    query_text = item.get("query", "")
    query_img_path = item.get("query_image") or item.get("image_query", "")
    text_buffer += f"User Query: {query_text}\n"
    
    if query_img_path:
        abs_path = get_abs_path(query_img_path, base_dir)
        if os.path.exists(abs_path):
            text_buffer += ">> [Context Image ID: QUERY_IMG#1] <<\n"
            content_parts.append({"type": "text", "text": text_buffer})
            text_buffer = "" 
            content_parts.append({"type": "image"})
            images_list.append(Image.open(abs_path).convert("RGB"))

    docs = item.get("doc", [])
    raw_images_nested = item.get("images", []) 

    for doc_idx, doc_content in enumerate(docs):
        text_buffer += f"\nDocument {doc_idx+1}:\n{doc_content}\n"
        if doc_idx < len(raw_images_nested) and isinstance(raw_images_nested[doc_idx], list):
            for img_idx, img_path in enumerate(raw_images_nested[doc_idx]):
                abs_path = get_abs_path(img_path, base_dir)
                if os.path.exists(abs_path):
                    img_id = f"IMG#{doc_idx+1}-{img_idx+1}"
                    text_buffer += f"\n>> [Context Image ID: {img_id}] <<\n"
                    content_parts.append({"type": "text", "text": text_buffer})
                    text_buffer = ""
                    content_parts.append({"type": "image"})
                    images_list.append(Image.open(abs_path).convert("RGB"))

    if text_buffer.strip():
        content_parts.append({"type": "text", "text": text_buffer})

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    messages.append({"role": "user", "content": content_parts})

    return messages, images_list

def worker_process(gpu_id: int, tasks: List[Dict], args, system_prompt: str, tmp_output_file: str):
    if not tasks: return
    print(f"[GPU {gpu_id}] Initializing on {len(tasks)} tasks.")
    device = f"cuda:{gpu_id}"
    
    try:
        model = MllamaForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": gpu_id} 
        )
        processor = AutoProcessor.from_pretrained(args.model_path)
    except Exception as e:
        print(f"[GPU {gpu_id}] Model load failed: {e}")
        return

    with open(tmp_output_file, "a", encoding="utf-8") as f_out:
        for item in tqdm(tasks, desc=f"GPU {gpu_id}", position=gpu_id):
            trace_id = item.get('trace_id', 'Unknown')
            try:
                messages, images_list = prepare_llama_input(item, args.base_dir, system_prompt)
                input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
                
                inputs = processor(images_list, input_text, add_special_tokens=False, return_tensors="pt").to(device) if images_list else \
                         processor(text=input_text, add_special_tokens=False, return_tensors="pt").to(device)

                input_len = inputs["input_ids"].shape[1]
                if input_len > args.max_input_tokens:
                    item["answer"] = "SKIPPED_DUE_TO_LENGTH"
                    f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f_out.flush()
                    continue

                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, eos_token_id=processor.tokenizer.eos_token_id)
                
                res_text = processor.decode(output[0][input_len:], skip_special_tokens=True).strip()
                item["answer"] = res_text
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                f_out.flush()
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache() 
                    item["answer"] = "SKIPPED_DUE_TO_OOM"
                    f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f_out.flush()
            except Exception as e:
                print(f"[GPU {gpu_id}] {trace_id} Error: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default=DEFAULT_CONFIG["base_dir"])
    parser.add_argument("--model_path", type=str, default=DEFAULT_CONFIG["model_path"])
    parser.add_argument("--input", type=str, default=DEFAULT_CONFIG["input_path"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--prompt", type=str, default=DEFAULT_CONFIG["prompt_file"])
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_CONFIG["max_new_tokens"])
    parser.add_argument("--max_input_tokens", type=int, default=DEFAULT_CONFIG["max_input_tokens"])
    args = parser.parse_args()

    # 1. Handle base directory
    base = os.path.abspath(args.base_dir)
    args.base_dir = base

    # 2. Handle model path as a direct absolute path
    args.model_path = os.path.abspath(args.model_path)

    # 3. Handle other paths relative to base_dir
    args.input = get_abs_path(args.input, base)
    args.output_dir = get_abs_path(args.output_dir, base)
    args.prompt = get_abs_path(args.prompt, base)

    # Auto-generate output file name
    model_folder_name = os.path.basename(args.model_path.strip('/'))
    final_output_path = os.path.join(args.output_dir, f"{model_folder_name}.jsonl")
    os.makedirs(args.output_dir, exist_ok=True)

    system_prompt = ""
    if os.path.exists(args.prompt):
        with open(args.prompt, "r", encoding="utf-8") as f:
            system_prompt = f.read().strip()

    processed_ids = get_processed_ids(final_output_path)
    num_gpus = torch.cuda.device_count()
    
    tasks = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            try:
                it = json.loads(line)
                if str(it.get("trace_id")) not in processed_ids: tasks.append(it)
            except: continue

    if not tasks:
        print("Done.")
        return

    print(f"--- Multi-GPU Inference ---")
    print(f"Model Path (Absolute): {args.model_path}")
    print(f"Base Directory: {base}")
    print(f"Tasks: {len(tasks)} | GPUs: {num_gpus}")

    chunk_size = math.ceil(len(tasks) / num_gpus)
    task_chunks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    
    mp.set_start_method('spawn', force=True)
    processes = []
    tmp_files = []

    for i in range(min(num_gpus, len(task_chunks))):
        tmp_file = os.path.join(args.output_dir, f"tmp_{model_folder_name}_gpu{i}.jsonl")
        tmp_files.append(tmp_file)
        processed_ids.update(get_processed_ids(tmp_file))
        current_chunk = [t for t in task_chunks[i] if str(t.get("trace_id")) not in processed_ids]

        p = mp.Process(target=worker_process, args=(i, current_chunk, args, system_prompt, tmp_file))
        p.start()
        processes.append(p)

    for p in processes: p.join()

    with open(final_output_path, "a", encoding="utf-8") as f_final:
        for tmp_file in tmp_files:
            if os.path.exists(tmp_file):
                with open(tmp_file, "r", encoding="utf-8") as f_tmp:
                    for line in f_tmp: f_final.write(line)
                os.remove(tmp_file)

    print(f"Finished. Saved to: {final_output_path}")

if __name__ == "__main__":
    main()
