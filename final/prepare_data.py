import os
import json
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import tqdm

def fix_and_validate_bbox(bbox):
    x_min, y_min, x_max, y_max = bbox
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    if x_min >= x_max or y_min >= y_max:
        return None
    return [x_min, y_min, x_max, y_max]

def get_all_annotations(data_dir):
    all_diagram_annotations = []
    class_names = set()
    skipped_bbox_count = 0
    for i in tqdm.tqdm(range(500), desc="Processing diagrams"):
        diagram_id = str(i)
        image_path = os.path.join(data_dir, "image_2", f"{diagram_id}.jpg")
        if not os.path.exists(image_path):
            continue
        img = cv2.imread(image_path)
        if img is None:
            continue
        height, width, _ = img.shape
        record = {
            "file_name": os.path.abspath(image_path),
            "image_id": i,
            "height": height,
            "width": width,
            "annotations": []
        }
        symbols_path = os.path.join(data_dir, diagram_id, f"{diagram_id}_symbols.npy")
        if os.path.exists(symbols_path):
            symbols = np.load(symbols_path, allow_pickle=True)
            for symbol in symbols:
                bbox = [int(c) for c in symbol[1]]
                validated_bbox = fix_and_validate_bbox(bbox)
                if not validated_bbox:
                    skipped_bbox_count += 1
                    continue
                class_name = str(symbol[2])
                class_names.add(class_name)
                record["annotations"].append({
                    "bbox": validated_bbox,
                    "bbox_mode": 1,
                    "category_name": class_name
                })
        words_path = os.path.join(data_dir, diagram_id, f"{diagram_id}_words.npy")
        if os.path.exists(words_path):
            words = np.load(words_path, allow_pickle=True)
            class_name = "text"
            class_names.add(class_name)
            for word in words:
                bbox = [int(c) for c in word[1]]
                validated_bbox = fix_and_validate_bbox(bbox)
                if not validated_bbox:
                    skipped_bbox_count += 1
                    continue
                record["annotations"].append({
                    "bbox": validated_bbox,
                    "bbox_mode": 1,
                    "category_name": class_name
                })
        all_diagram_annotations.append(record)
    return all_diagram_annotations, sorted(list(class_names))

def convert_to_coco_format(dataset_dicts, class_to_id):
    for record in dataset_dicts:
        for anno in record["annotations"]:
            anno["category_id"] = class_to_id[anno["category_name"]]
    return dataset_dicts


if __name__ == "__main__":
    DATA_DIR = "dataset"
    OUTPUT_DIR = "processed_data"
    all_annotations, class_names = get_all_annotations(DATA_DIR)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    all_annotations = convert_to_coco_format(all_annotations, class_to_id)
    train_data, val_data = train_test_split(all_annotations, test_size=0.2, random_state=42)
    with open(os.path.join(OUTPUT_DIR, "train_annotations.json"), "w") as f:
        json.dump(train_data, f)
    with open(os.path.join(OUTPUT_DIR, "val_annotations.json"), "w") as f:
        json.dump(val_data, f)
    with open(os.path.join(OUTPUT_DIR, "class_map.json"), "w") as f:
        json.dump(class_to_id, f)
