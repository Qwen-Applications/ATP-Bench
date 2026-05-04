import json
import os
import sys
import argparse
import math
import multiprocessing as mp
import requests
from io import BytesIO
from typing import List, Dict, Set, Tuple, Optional
from PIL import Image
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# =============================================================================
# 1. Default Configuration
# =============================================================================
DEFAULT_CONFIG = {
    "base_dir": "",
    # Model path is treated as an absolute path directly
    "model_path": "Abs_path_to_your/OpenGVLab/InternVL3_5-14B", 
    "input_path": "data/data.jsonl",
    "output_dir": "results/", 
    "prompt_file": "inference/prompt.txt",
    "max_new_tokens": 2048,
    "max_input_tokens": 10000, 
    "max_num_patches": 2,     
    "gpus": "1,2,3,4,5,6,7"
}

# =============================================================================
# 2. Path and Image Utilities
# =============================================================================
def get_abs_path(path: str, base_dir: str) -> str:
    if not path: return ""
    if path.startswith(('http://', 'https://')): return path
    if os.path.isabs(path): return path
    return os.path.normpath(os.path.join(base_dir, path))

def fetch_pil_image(image_path: str) -> Optional[Image.Image]:
    try:
        if image_path.startswith(('http://', 'https://')):
            response = requests.get(image_path, timeout=10)
            response.raise_for_status()
            return Image.open(BytesIO(response.content)).convert('RGB')
        else:
            return Image.open(image_path).convert('RGB')
    except:
        return None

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

def worker_process(worker_idx, physical_gpu_id, tasks, args, system_prompt, tmp_output_file):
    # Set environment variables for GPU isolation
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_id)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # Delayed imports for multiprocessing compatibility
    import torch
    import gc
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    from transformers import AutoModel, AutoTokenizer

    def build_transform(input_size=448):
        return T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height
        target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= max_num)
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
        
        best_ratio = (1, 1)
        min_diff = float('inf')
        for r in target_ratios:
            diff = abs(aspect_ratio - (r[0]/r[1]))
            if diff < min_diff:
                min_diff = diff
                best_ratio = r
        
        target_width = image_size * best_ratio[0]
        target_height = image_size * best_ratio[1]
        resized_img = image.resize((target_width, target_height))
        
        processed_images = []
        for i in range(best_ratio[0] * best_ratio[1]):
            box = ((i % best_ratio[0]) * image_size, (i // best_ratio[0]) * image_size,
                   ((i % best_ratio[0]) + 1) * image_size, ((i // best_ratio[0]) + 1) * image_size)
            processed_images.append(resized_img.crop(box))
        if use_thumbnail and len(processed_images) != 1:
            processed_images.append(image.resize((image_size, image_size)))
        return processed_images

    device = "cuda:0"
    print(f"Worker {worker_idx} loading model to Physical GPU {physical_gpu_id}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
        model = AutoModel.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            use_flash_attn=True, trust_remote_code=True, device_map={"": 0}
        ).eval()
    except Exception as e:
        print(f"GPU {physical_gpu_id} Load Failed: {e}")
        return

    transform = build_transform(input_size=448)
    TOKENS_PER_PATCH = 256

    with open(tmp_output_file, "a", encoding="utf-8") as f_out:
        for item in tqdm(tasks, desc=f"GPU {physical_gpu_id}", position=worker_idx):
            gc.collect()
            torch.cuda.empty_cache()
            
            img_cache = {}
            try:
                # Resolve image paths using base_dir
                paths = []
                q_img_rel = item.get("query_image") or item.get("image_query")
                if q_img_rel: paths.append(get_abs_path(q_img_rel, args.base_dir))
                
                for doc_imgs in item.get("images", []):
                    if isinstance(doc_imgs, list):
                        for p in doc_imgs: paths.append(get_abs_path(p, args.base_dir))
                
                for p in paths:
                    if p not in img_cache: img_cache[p] = fetch_pil_image(p)

                pixel_values_list = []
                num_patches_list = []
                
                def get_tokens(text, patches):
                    return len(tokenizer.encode(text)) + sum(patches) * TOKENS_PER_PATCH

                # Build prompt
                current_prompt = f"{system_prompt}\n\nUser Query: {item.get('query', '')}\n" if system_prompt else f"User Query: {item.get('query', '')}\n"
                
                # Add Query Image
                if q_img_rel and img_cache.get(get_abs_path(q_img_rel, args.base_dir)):
                    pil_img = img_cache[get_abs_path(q_img_rel, args.base_dir)]
                    imgs = dynamic_preprocess(pil_img, max_num=args.max_num_patches)
                    tensors = torch.stack([transform(im) for im in imgs])
                    tag = ">> [Query Image] <image>\n"
                    if get_tokens(current_prompt + tag, num_patches_list + [tensors.shape[0]]) < args.max_input_tokens:
                        current_prompt += tag
                        pixel_values_list.append(tensors)
                        num_patches_list.append(tensors.shape[0])

                docs = item.get("doc", [])
                raw_imgs = item.get("images", [])
                
                # Document and document image processing
                for i, d_text in enumerate(docs):
                    d_header = f"\nDocument {i+1}:\n{d_text}\n"
                    d_tensors, d_tags = [], ""
                    if i < len(raw_imgs) and isinstance(raw_imgs[i], list):
                        for img_path in raw_imgs[i]:
                            abs_p = get_abs_path(img_path, args.base_dir)
                            if img_cache.get(abs_p):
                                imgs = dynamic_preprocess(img_cache[abs_p], max_num=args.max_num_patches)
                                ts = torch.stack([transform(im) for im in imgs])
                                d_tensors.append(ts)
                                d_tags += "<image>\n"
                    
                    potential_patches = num_patches_list + [t.shape[0] for t in d_tensors]
                    if get_tokens(current_prompt + d_header + d_tags, potential_patches) < args.max_input_tokens:
                        current_prompt += (d_header + d_tags)
                        pixel_values_list.extend(d_tensors)
                        for t in d_tensors: num_patches_list.append(t.shape[0])
                    else: break

                # Inference
                pixel_values = torch.cat(pixel_values_list, dim=0).to(torch.bfloat16).to(device) if pixel_values_list else None
                with torch.inference_mode():
                    response = model.chat(tokenizer, pixel_values, current_prompt, 
                                         dict(max_new_tokens=args.max_new_tokens, do_sample=False),
                                         num_patches_list=num_patches_list if len(num_patches_list) > 1 else None)

                item["answer"] = response.strip()
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                f_out.flush()
                
                del pixel_values, pixel_values_list
            except torch.cuda.OutOfMemoryError:
                print(f"GPU {physical_gpu_id} OOM Skipping TraceID {item.get('trace_id')}")
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Worker Exception: {e}")

# =============================================================================
# 4. Main Entry Point
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default=DEFAULT_CONFIG["base_dir"])
    parser.add_argument("--model_path", type=str, default=DEFAULT_CONFIG["model_path"])
    parser.add_argument("--input", type=str, default=DEFAULT_CONFIG["input_path"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--prompt", type=str, default=DEFAULT_CONFIG["prompt_file"])
    parser.add_argument("--max_input_tokens", type=int, default=DEFAULT_CONFIG["max_input_tokens"])
    parser.add_argument("--max_num_patches", type=int, default=DEFAULT_CONFIG["max_num_patches"])
    parser.add_argument("--gpus", type=str, default=DEFAULT_CONFIG["gpus"])
    args = parser.parse_args()
    
    # Path Normalization
    base = os.path.abspath(args.base_dir)
    args.base_dir = base
    args.model_path = os.path.abspath(args.model_path)
    args.input = get_abs_path(args.input, base)
    args.output_dir = get_abs_path(args.output_dir, base)
    args.prompt = get_abs_path(args.prompt, base)
    args.max_new_tokens = DEFAULT_CONFIG["max_new_tokens"]

    available_gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    num_workers = len(available_gpus)
    os.makedirs(args.output_dir, exist_ok=True)
    
    system_prompt = ""
    if os.path.exists(args.prompt):
        with open(args.prompt, "r", encoding="utf-8") as f: system_prompt = f.read().strip()

    model_folder_name = os.path.basename(args.model_path.strip('/'))
    final_output_path = os.path.join(args.output_dir, f"{model_folder_name}.jsonl")
    
    processed_ids = get_processed_ids(final_output_path)
    tasks = []
    if not os.path.exists(args.input):
        print(f"Error: Input not found at {args.input}")
        return

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            try:
                it = json.loads(line)
                if str(it.get("trace_id")) not in processed_ids: tasks.append(it)
            except: continue

    if not tasks:
        print("All tasks processed.")
        return

    print(f"Starting Inference: {len(tasks)} tasks | GPUs: {available_gpus}")

    chunk_size = math.ceil(len(tasks) / num_workers)
    task_chunks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    
    # Use spawn for torch + multiprocessing
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    processes = []
    tmp_files = []

    for i in range(min(num_workers, len(task_chunks))):
        gpu_id = available_gpus[i]
        tmp_file = os.path.join(args.output_dir, f"tmp_{model_folder_name}_gpu{gpu_id}.jsonl")
        tmp_files.append(tmp_file)
        
        # Local deduplication for temp files
        chunk_processed = get_processed_ids(tmp_file)
        current_chunk = [t for t in task_chunks[i] if str(t.get("trace_id")) not in chunk_processed]
        
        p = mp.Process(target=worker_process, args=(i, gpu_id, current_chunk, args, system_prompt, tmp_file))
        p.start()
        processes.append(p)

    for p in processes: p.join()

    # Merge results
    with open(final_output_path, "a", encoding="utf-8") as f_final:
        for tmp_file in tmp_files:
            if os.path.exists(tmp_file):
                with open(tmp_file, "r", encoding="utf-8") as f_tmp:
                    for line in f_tmp: f_final.write(line)
                os.remove(tmp_file)
    print(f"Completed. Results saved to {final_output_path}")

if __name__ == "__main__":
    main()
