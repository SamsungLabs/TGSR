"""Ask a remote MLLM (e.g. Qwen2.5-VL-72B served by vLLM) to recognize the text in every cropped image.

Input : a folder of crops written by crop_text_regions.py
Output: --output_path          one json line per crop: {"filename": ..., "output_str": <recognized text or "N/A">}
        <output_path>_reformatted.json   {img_id: {"x1_y1_x2_y2": recognized text or "N/A"}}, the SA-Text-HTD label format

Rerunning with the same --output_path skips crops that are already answered.
"""
import argparse
import base64
import json
import os
import time
from multiprocessing.pool import ThreadPool

from openai import OpenAI
from tqdm import tqdm

PROMPT = ("Please check whether the text in the image is recognizable or not. "
          "If yes, also recognize the text in that image. Otherwise, output 'N/A'. "
          "Answer only the recognized text or N/A")
SYSTEM_PROMPT = "You are an expert at recognizing texts on images."


def encode_image(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def recognize(task):
    client, args, filename = task
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{encode_image(os.path.join(args.sr_folder, filename))}"}},
        ]},
    ]
    for attempt in range(1, args.max_retries + 1):
        try:
            response = client.chat.completions.create(model=args.model, messages=messages)
            output = response.choices[0].message.content
            if output is not None:
                return {"filename": filename, "output_str": output.strip()}
        except Exception as e:
            print(f'{filename}: attempt {attempt} failed: {e}')
            time.sleep(1)
    return {"filename": filename}  # no answer; picked up again on the next run


def read_results(path):
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if 'output_str' in d:
                        results[d['filename']] = d['output_str']
    return results


def reformat(results, path):
    """{filename: text} -> {img_id: {"x1_y1_x2_y2": text}}; filenames look like <img_id>-crop_<i>_bbox_<x1>_<y1>_<x2>_<y2>_text_<...>."""
    labels = {}
    for filename, text in results.items():
        img_id = filename.split('-crop_')[0]
        bbox = filename.split('bbox_')[1].split('_text')[0]
        labels.setdefault(img_id, {})[bbox] = text
    with open(path, 'w') as f:
        json.dump(labels, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sr_folder', required=True, help='folder with the cropped images')
    parser.add_argument('--output_path', required=True, help='results file (json lines)')
    parser.add_argument('--base_url', default=os.environ.get('LLM_BASE_URL', 'http://localhost:8000/v1'),
                        help='OpenAI-compatible endpoint (env LLM_BASE_URL)')
    parser.add_argument('--model', default=os.environ.get('LLM_MODEL', 'Qwen/Qwen2.5-VL-72B-Instruct'),
                        help='model name as served by the endpoint (env LLM_MODEL)')
    parser.add_argument('--api_key', default=os.environ.get('LLM_API_KEY', 'EMPTY'),
                        help='API key (env LLM_API_KEY); any string for a local vLLM server')
    parser.add_argument('--thread', type=int, default=100, help='number of concurrent requests')
    parser.add_argument('--max_retries', type=int, default=5)
    args = parser.parse_args()

    done = read_results(args.output_path)
    todo = sorted(f for f in os.listdir(args.sr_folder)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg')) and f not in done)
    print(f'{len(done)} crops already done, {len(todo)} to process')

    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=120)
    failed = 0
    with ThreadPool(args.thread) as pool, open(args.output_path, 'a') as out:
        tasks = [(client, args, f) for f in todo]
        for result in tqdm(pool.imap_unordered(recognize, tasks), total=len(tasks)):
            if 'output_str' in result:
                out.write(json.dumps(result) + '\n')
                out.flush()
            else:
                failed += 1

    results = read_results(args.output_path)
    root, ext = os.path.splitext(args.output_path)
    reformat(results, f'{root}_reformatted{ext or ".json"}')
    print(f'Recognized {len(results)} crops, {failed} failed' + (' - rerun to retry them' if failed else ''))


if __name__ == '__main__':
    main()
