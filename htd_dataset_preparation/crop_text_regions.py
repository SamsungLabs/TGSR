"""Crop every GT text region out of a folder of restored (SR) images.

Each crop is saved as
    <img_id>-crop_<i>_bbox_<x1>_<y1>_<x2>_<y2>_text_<gt text>.jpg
into one flat output folder, which is the input of query_llm_text_recognition.py.
"""
import argparse
import json
import os

from PIL import Image, ImageOps
from tqdm import tqdm


def pad_image_to_min_size(img, min_size):
    """Pad with white so both sides are at least min_size (tiny crops are not recognizable by the MLLM)."""
    width, height = img.size
    pad_w = max(0, min_size - width)
    pad_h = max(0, min_size - height)
    if pad_w == 0 and pad_h == 0:
        return img
    left, top = pad_w // 2, pad_h // 2
    return ImageOps.expand(img, border=(left, top, pad_w - left, pad_h - top), fill='white')


def get_text_instances(entry):
    """Annotation entries are either {'0': {'text_instances': [...]}} or {'text_instances': [...]}."""
    if '0' in entry and 'text_instances' in entry['0']:
        return entry['0']['text_instances']
    return entry.get('text_instances', [])


def safe_text(text, max_len=50):
    """The GT text only decorates the filename (it is not parsed later); keep it filesystem-safe."""
    text = ''.join(c for c in text if c not in '/\\\0')
    return text[:max_len]


def crop_text_regions(sr_folder, annotation_json, output_folder, filename_pattern, min_size):
    os.makedirs(output_folder, exist_ok=True)
    with open(annotation_json, 'r') as f:
        annotations = json.load(f)

    num_crops, num_missing = 0, 0
    for img_id, entry in tqdm(annotations.items()):
        instances = [t for t in get_text_instances(entry) if 'bbox' in t]
        if not instances:
            print(f'Warning: no bounding boxes for {img_id}')
            continue

        image_file = os.path.join(sr_folder, filename_pattern.format(img_id=img_id))
        if not os.path.exists(image_file):
            print(f'Warning: image not found: {image_file}')
            num_missing += 1
            continue
        img = Image.open(image_file).convert('RGB')

        for i, instance in enumerate(instances):
            x1, y1, x2, y2 = [int(round(v)) for v in instance['bbox']]  # [x1, y1, x2, y2] in pixels
            crop = pad_image_to_min_size(img.crop((x1, y1, x2, y2)), min_size)
            name = f"{img_id}-crop_{i}_bbox_{x1}_{y1}_{x2}_{y2}_text_{safe_text(instance.get('text', ''))}.jpg"
            crop.save(os.path.join(output_folder, name))
            num_crops += 1

    print(f'Saved {num_crops} crops to {output_folder} ({num_missing} images missing)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Crop GT text regions from restored images')
    parser.add_argument('--sr_folder', required=True,
                        help='folder with the restored images (e.g. exp_args.save_val_img_dir of val.py)')
    parser.add_argument('--annotation_json', required=True,
                        help='GT annotation json, e.g. SA-Text-test annotations or restoration_dataset.json: '
                             '{img_id: {"text_instances": [{"bbox": [x1, y1, x2, y2], "text": ...}]}}')
    parser.add_argument('--output_folder', required=True, help='folder for the cropped images')
    parser.add_argument('--filename_pattern', default='restored_{img_id}.png',
                        help='restored image filename for an annotation key (default matches val.py)')
    parser.add_argument('--min_size', type=int, default=56,
                        help='pad crops with white to at least this width and height')
    args = parser.parse_args()
    crop_text_regions(args.sr_folder, args.annotation_json, args.output_folder,
                      args.filename_pattern, args.min_size)
