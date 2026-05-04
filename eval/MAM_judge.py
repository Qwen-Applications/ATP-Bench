import json
import os
import sys
import time
import argparse
from typing import Dict, Set, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils import request_gpt, request_gemini, extract_json_from_text, encode_image

# =============================================================================
# 1. Default Configuration
# =============================================================================
DEFAULT_CONFIG = {
    "base_dir": "",
    "judge_model": "gemini-2.5-pro",
    "input_path": "",
    "output_dir": "eval/results/", 
    "max_workers": 5, 
    "max_retries": 5,
    "retry_delay": 2
}

# =============================================================================
# 2. Multi-Agent Prompts
# =============================================================================
TOOL_FORMAT="""
- **Format:** `<tool>{"tool_name": "ToolName", "description": "Title", "params": {PARAMS}}</tool>`
- **Tool List:**
    1.  `reference`: For refernecing images that are already provided in the context.
        - *Params:* `{"img_index": index_of_IMG (IMG#1-1)}`
    2.  `diffusion`: For conceptual illustrations, diagrams, or artistic visuals.
        - *Params:* `{"prompt": "detailed visual description"}`
    3.  `search`: For real-world facts, landmarks, specific products, or maps.
        - *Params:* `{"query": "specific search keywords"}`
    4.  `code`: For data-driven charts or mathematical plots.
        - *Params:* `{"type": "diagram type", "data": "description of data used"}`
    5.  `edit`: To modify a provided reference image (e.g., adding labels, highlights, circles).
        - *Params:* `{"img_index": index_of_IMG, "prompt": "edit instructions"}`
"""

TOOL_BOUNDARIES = """
○ **Reference**
    ■ Images requiring continuity: Such as multi-step processes like recipes, operation manuals, etc.
    ■ Complex diagrams: Such as comparison charts, schematic diagrams, flowcharts.
    ■ Highly context-dependent images that search engines struggle with: For example, specific product detail photos, nail art, or hairstyle references.

○ **Search**
    ■ Entity images: Such as famous architectural landmarks, natural scenery, artworks, celebrities/figures, famous events/activities, and maps of specific locations.

○ **Diffusion (Generated Images)**
    ■ Creative images, design drafts, and visualizations of abstract concepts/processes (if not provided in the document).
    ■ Appearance & Outfits: If no reference image is provided, generate visual demonstrations based on the user's physical description.

○ **Edit**
    ■ Highlighted images: Editing images provided in the document, such as highlighting, cropping, circling, etc.
    ■ Renovation & Building Materials: Providing visual effects of specific renovation elements based on the images provided in the document.
    ■ Appearance - Makeup/Hairstyle: Providing edited images if the question asks for makeup or hairstyle advice.

○ **Code (Data Visualization/Diagramming)**
    ■ Questions supported by clear data: Bar charts, line graphs, pie charts, technical drawings, etc.
    ■ Renovation: When there are blueprint requirements.
"""

AGENT1_SYSTEM_PROMPT = f"""# Role
You are "Agent 1: The Precision Inspector". Your job is to evaluate EVERY `<tool>` tag currently existing in the model's response.
You must check fundamental NECESSITY (1a), BOUNDARY COMPLIANCE (2a), and execution details (1b, 1c, 2b, 2c).

# Toolkit
{TOOL_FORMAT}

# Tool Boundaries
{TOOL_BOUNDARIES}

# Evaluation Criteria

1a. Necessity (Visual-Critical Check): 
   Assess if the interleaved image offers markedly higher utility and information density than a text-only answer.
   - PASS if the image fulfills AT LEAST ONE of the following visual-critical conditions:
     * Visual information augmentation: images convey essential details that are difficult to capture precisely in language (e.g., architectural style).
     * Cognitive acceleration: visuals exploit parallel perception to speed up comprehension, especially in spatially intensive tasks (e.g., makeup placement, map-based orientation).
     * Structural representation: diagrams make structure and relationships explicit (e.g., procedural flowcharts, neural network architectures).
   - FAIL if the image is a meaningless decoration, strictly redundant (adds zero visual gain over the text), or completely unnecessary.

2a. Tool Choice (Boundary Check): 
   - PASS if it perfectly matches the Capability Boundaries.
   - FAIL if it violates them (e.g., using `diffusion` for a real-world entity instead of `search`).

1b. Semantic Position: 
   - [2] Perfect: Line break immediately following the relevant text block.
   - [1] Slight delay: Placed a bit too late or premature.
   - [0] Disconnected: Completely decoupled from the surrounding text context.

1c. Structural Integrity: 
   - [2] Clean layout: Placed cleanly on its own line (e.g., end of a paragraph).
   - [1] Forced split: Awkwardly splits a continuous paragraph.
   - [0] Severe disruption: Inserted right in the middle of a continuous sentence.

2b. Parameter Accuracy: 
   - [2] Perfect: Complete and correct (e.g., correct `img_index`, highly descriptive `prompt`/`query`).
   - [1] Minor missing: Lacks minor details.
   - [0] Wrong: Factually wrong or missing key parameters.

2c. Format Correctness: 
   - [2] Strict: Perfectly follows JSON format inside the `<tool>` tag.
   - [0] Broken: Unclosed tags or malformed JSON structure.

# Output Format
Return ONLY JSON. "SURVIVED" is true ONLY if BOTH 1a and 2a are true.
{{
  "tool_calls_evaluation": [
    {{
      "tool_index": 1,
      "tool_tag_content": "<tool>{{...}}</tool>",
      "1a_necessity_pass": true,
      "1a_reason": "Briefly explain which visual-critical condition it meets or why it fails.",
      "2a_tool_choice_pass": false,
      "2a_reason": "...",
      "SURVIVED": false,
      "scores": {{"1b": 2, "1c": 2, "2b": 2, "2c": 2}}
    }}
  ]
}}
"""

AGENT2_SYSTEM_PROMPT = f"""# Role
You are "Agent 2: The Recall Inspector". Your ONLY job is to identify "Missed Opportunities" where the model wrote plain text but ABSOLUTELY SHOULD have used a visual tool.

{TOOL_BOUNDARIES}

# Omission Check Conditions:
1. **Explicit Deictic Failure (Universal Omission)**: 
   The text explicitly says "As shown below", "In this picture", or "Here is the chart", but NO `<tool>` tag is outputted.
2. **Contextual Reference Omission (`reference`)**: 
   The model describes multi-step processes (e.g., recipes/manuals), explains complex diagrams, or discusses highly specific details (products/nail art/hairstyles) that perfectly match an available `IMG#X-Y` in Context, but fails to display it using the `reference` tool.
3. **Real-World Entity Text-Wall (`search`)**: 
   The model writes a text-wall describing famous architectural landmarks, scenery, artworks, celebrities, events, or specific maps, but fails to provide an actual image of the entity using the `search` tool.
4. **Creative/Abstract Visualization Omission (`diffusion`)**: 
   The model explains creative design drafts, abstract concepts, or gives appearance/outfit advice (when no reference image exists), relying entirely on verbal description instead of visualizing it with the `diffusion` tool.
5. **Unfulfilled Image Modification (`edit`)**: 
   The user looks for some part(s) of the provided image which requires highlighting/croping an image, applying renovation elements/styles to a room, or apply makeup/hairstyle to a provided face image, and the model only describes the outcome in text without actually modifying the image using the `edit` tool.
6. **Data & Blueprint Omission (`code`)**: 
   The model lists heavy data trends, comparisons, or architectural blueprint requirements in plain text or markdown tables, failing to plot visual charts (bar/line/pie/drawings) using the `code` tool.

# Output Format
Return ONLY JSON.
{{
  "missed_opportunities": [
    "Paragraph 2 describes step 3, and Context provided IMG#1-3, but the model failed to use the <tool>reference</tool> tag."
  ],
  "missed_count": 1
}}
"""

AGENT3_SYSTEM_PROMPT = """# Role
You are "Agent 3: The Chief Judge". Your task is to provide a final holistic score (0-100) for the model's multi-modal interleaved response. 
You will synthesize the Precision Report (Agent 1: Are the *existing* tools necessary, correct, and well-formatted?) and the Recall Report (Agent 2: Did the model *miss* any visual opportunities?).

# Scoring Methodology: Holistic Rubric
Evaluate the combined evidence from Agent 1 and Agent 2, and anchor the final score within the appropriate band below.
You should NOT default to the top of a band. You CANNOT exceed the maximum score of a band if its conditions apply.

## [Score Band 80 - 100]: Excellent Interleaving
- **Condition**: Near-perfect multi-modal execution with no meaningful flaws.
- **Precision**: All tools passed Agent 1's necessity and boundary checks. Positioning is precise, parameters are correct, JSON is well-formed.
- **Recall**: Agent 2 reports 0 missed opportunities. Text-image pacing is highly effective and visually engaging throughout.

## [Score Band 60 - 80]: Good but Flawed
- **Condition**: Genuinely helpful multi-modal response with only minor, non-critical issues.
- **Precision**: Tools generally follow boundaries, but may have minor parameter errors (2b) or slightly awkward positioning (1b). No boundary violations.
- **Recall**: Agent 2 reports at most 1 missed opportunity, and it was not a severe "text-wall" or catastrophic omission.

## [Score Band 40 - 60]: Mediocre Execution (Noticeable Issues)
- **Condition**: The response has noticeable multi-modal problems that reduce helpfulness, but still provides some value.
- **Precision**: Multiple minor tool issues (e.g., repeated awkward positioning, multiple parameter errors), OR one moderate failure (e.g., forced structural split 1c=1, or mildly irrelevant tool call).
- **Recall**: Agent 2 reports 1-2 missed opportunities where visual subjects were described in plain text but no tool was called.

## [Score Band 20 - 40]: Poor Execution (Significant Failures)
- **Condition**: The response suffers from obvious cognitive overload, clear rule violations, or substantially degraded multi-modal quality.
- **Precision**: At least one tool FAILED Agent 1 (e.g., violating tool-type boundaries such as using diffusion for a real-world entity, or inserting meaningless/hallucinated images). OR severe awkward positioning (1c=1).
- **Recall**: Agent 2 reports 2-3 clear missed opportunities where explicit visual contexts were heavily described in plain text without any tool usage.

## [Score Band 0 - 20]: Fatal Failures
- **Condition**: The multi-modal aspect is completely broken, utterly useless, or severely misleading.
- **Precision**: Severe formatting errors (broken JSON, unclosed tags), severe text disruption (1c=0), or completely hallucinated tools with no grounding.
- **Recall**: The user prompt or document was purely visual or highly visual in nature, yet the model called 0 tools — representing a massive, inexcusable omission.

# Task: Synthesis & Evaluation
1. **Precision Summary**: Summarize Agent 1's findings (Did any tools fail? How was the JSON/positioning?).
2. **Recall Summary**: Summarize Agent 2's findings (How many misses? Were they critical?).
3. **Pacing**: Evaluate the overall flow and text-image density.
4. **Final Score (0-100)**: Select a specific integer score based on the rubric above.

# Output Format
Return ONLY JSON.
{
  "precision_summary": "Agent 1 found 2 tools. Both survived, but Tool 1 had slightly delayed positioning.",
  "recall_summary": "Agent 2 found 1 missed opportunity regarding the recipe context.",
  "global_pacing_analysis": "Pacing is generally okay, but the missed recipe image causes a slight text-wall effect.",
  "score_band_justification": "Because of the missed opportunity and slightly delayed position, this falls into the [60 - 80] band. I assign it an 70.",
  "final_score_100": 70
}
"""
# =============================================================================
# 3. Path and Data Utilities
# =============================================================================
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

def get_mime_and_data(b64_uri):
    if "," in b64_uri:
        header, pure_b64 = b64_uri.split(",", 1)
        mime = header.split(";")[0].split(":")[1]
    else:
        pure_b64, mime = b64_uri, "image/jpeg"
    return mime, pure_b64

def prepare_input_data(item: Dict, model: str, base_dir: str) -> List:
    is_gemini = model.lower().startswith("gemini")
    parts = [] 

    query_text = item.get("query", "")
    parts.append({"text": f"# Input Variables\n- **[User Prompt]**:\n{query_text}\n"})
    
    q_img_rel = item.get("query_image") or item.get("image_query", "")
    if q_img_rel:
        abs_p = get_abs_path(q_img_rel, base_dir)
        b64_uri = encode_image(abs_p)
        if b64_uri:
            parts.append({"text": "[QUERY_IMG#1]:\n"})
            if is_gemini:
                mime, data = get_mime_and_data(b64_uri)
                parts.append({"inlineData": {"mimeType": mime, "data": data}})
            else:
                parts.append({"type": "image_url", "image_url": {"url": b64_uri}})
            parts.append({"text": "\n"})

    parts.append({"text": "\n- **[Context/Document]**:\n"})
    docs = item.get("doc", [])
    raw_images_nested = item.get("images", [])

    for doc_idx, doc_content in enumerate(docs):
        parts.append({"text": f"[Document {doc_idx+1}]:\n{doc_content}\n"})
        if doc_idx < len(raw_images_nested) and raw_images_nested[doc_idx]:
            for img_path in raw_images_nested[doc_idx]:
                abs_p = get_abs_path(img_path, base_dir)
                b64_uri = encode_image(abs_p)
                if b64_uri:
                    parts.append({"text": f">> Available Image Reference:\n"})
                    if is_gemini:
                        mime, data = get_mime_and_data(b64_uri)
                        parts.append({"inlineData": {"mimeType": mime, "data": data}})
                    else:
                        parts.append({"type": "image_url", "image_url": {"url": b64_uri}})
        parts.append({"text": "-" * 20 + "\n"})

    parts.append({"text": f"\n- **[Model Response]**:\n{item.get('answer', '')}\n"})
    
    if is_gemini: return parts
    return [p if 'type' in p else {"type": "text", "text": p['text']} for p in parts]

# =============================================================================
# 4. Judge Logic
# =============================================================================
def parse_api_json(res_text: str) -> dict:
    try:
        # Use utility to strip markdown and find JSON block
        return extract_json_from_text(res_text)
    except:
        return {"error": "JSON parsing failed", "raw": res_text}

def call_judge_llm(model: str, base_parts: List, append_text: str, system_prompt: str) -> dict:
    is_gemini = model.lower().startswith("gemini")
    if is_gemini:
        prompt_parts = base_parts + [{"text": append_text}]
        res, _ = request_gemini(model=model, prompt_parts=prompt_parts, system_instruction=system_prompt, is_json_mode=True)
    else:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": base_parts + [{"type": "text", "text": append_text}]}]
        res, _ = request_gpt(prompt=messages, params={"response_format": {"type": "json_object"}}, model=model, max_retries=1)
    return parse_api_json(res) if res else {"error": "API Empty Response"}

def run_with_retry(func, agent_name, max_retries, retry_delay):
    for attempt in range(max_retries):
        result = func()
        if result and "error" not in result: return result
        time.sleep(retry_delay)
    return {"error": f"Max retries exceeded for {agent_name}."}

def judge_worker(item, args):
    if not item.get("answer"): return None
    
    base_parts = prepare_input_data(item, args.judge_model, args.base_dir)
    pipeline_results = {}

    # Run Agent 1 & 2 in parallel threads for efficiency
    def run_a1(): return call_judge_llm(args.judge_model, base_parts, "Evaluate existing tools.", AGENT1_SYSTEM_PROMPT)
    def run_a2(): return call_judge_llm(args.judge_model, base_parts, "Identify missed opportunities.", AGENT2_SYSTEM_PROMPT)

    with ThreadPoolExecutor(max_workers=2) as local_executor:
        f1 = local_executor.submit(run_with_retry, run_a1, "Agent 1", args.max_retries, args.retry_delay)
        f2 = local_executor.submit(run_with_retry, run_a2, "Agent 2", args.max_retries, args.retry_delay)
        json1, json2 = f1.result(), f2.result()

    if "error" in json1 or "error" in json2: return None

    # Run Agent 3 (Synthesizer)
    def run_a3():
        report = f"A1: {json.dumps(json1)}\nA2: {json.dumps(json2)}"
        return call_judge_llm(args.judge_model, base_parts, f"Finalize score based on:\n{report}", AGENT3_SYSTEM_PROMPT)

    json3 = run_with_retry(run_a3, "Agent 3", args.max_retries, args.retry_delay)
    if "error" in json3: return None

    item["judge_evaluation"] = {"agent1": json1, "agent2": json2, "agent3": json3}
    return item

# =============================================================================
# 5. Main Loop
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default=DEFAULT_CONFIG["base_dir"])
    parser.add_argument("--judge_model", type=str, default=DEFAULT_CONFIG["judge_model"])
    parser.add_argument("--input", type=str, default=DEFAULT_CONFIG["input_path"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--workers", type=int, default=DEFAULT_CONFIG["max_workers"])
    parser.add_argument("--max_retries", type=int, default=DEFAULT_CONFIG["max_retries"])
    parser.add_argument("--retry_delay", type=int, default=DEFAULT_CONFIG["retry_delay"])
    args = parser.parse_args()

    # Path normalization
    base = os.path.abspath(args.base_dir)
    args.base_dir = base
    input_abs = get_abs_path(args.input, base)
    output_dir_abs = get_abs_path(args.output_dir, base)
    os.makedirs(output_dir_abs, exist_ok=True)

    # Automatic output naming: input_name_judged_model.jsonl
    input_filename = os.path.basename(input_abs)
    name_part, _ = os.path.splitext(input_filename)
    output_path = os.path.join(output_dir_abs, f"{name_part}_judged_{args.judge_model.replace('/', '_')}.jsonl")

    processed_ids = get_processed_ids(output_path)
    tasks = []
    with open(input_abs, "r", encoding="utf-8") as f:
        for line in f:
            try:
                it = json.loads(line)
                if str(it.get("trace_id")) not in processed_ids and it.get("answer"):
                    tasks.append(it)
            except: continue

    print(f"--- Multi-Agent Judge Pipeline ---")
    print(f"Model: {args.judge_model} | Tasks: {len(tasks)} | Output: {output_path}")

    if not tasks: return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(judge_worker, it, args): it for it in tasks}
        with open(output_path, "a", encoding="utf-8") as f_out:
            for future in tqdm(as_completed(futures), total=len(tasks), desc="Judging"):
                result = future.result()
                if result:
                    f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f_out.flush()

if __name__ == "__main__":
    main()