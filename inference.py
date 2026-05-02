import argparse
import gc
import heapq
import itertools
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration


LOCAL_MODEL_DIR = "./qwen2_vl_7b_local"
STITCHED_MAP_PATH = "./stitched_map.png"
SUBMISSION_PATH = "./submission.csv"
ROTATIONS = (0, 90, 180, 270)


def aggressive_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported angle: {angle}")


def extract_patch_number(path: Path) -> int:
    # 🚀 FIX: Handles both "patch_1.png" and "image_1.png" format seamlessly
    match = re.search(r"(?:patch|image)_(\d+)\.png$", path.name)
    if not match:
        raise ValueError(f"Unexpected patch filename: {path.name}")
    return int(match.group(1))


@dataclass(order=True)
class EdgeHypothesis:
    src: int
    dst: int
    src_angle: int
    dst_angle: int
    inliers: int
    H_dst_to_src: np.ndarray


class PyTorchGPU_Matcher:
    def __init__(self, ratio_test: float = 0.85, min_inliers: int = 4):
        self.ratio_test = ratio_test
        self.min_inliers = min_inliers
        self.detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.03)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def detect(self, img_bgr: np.ndarray):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray_enhanced = self.clahe.apply(gray)
        keypoints, descriptors = self.detector.detectAndCompute(gray_enhanced, None)

        if keypoints is None or descriptors is None:
            return None, None

        points = np.float32([keypoint.pt for keypoint in keypoints])
        return descriptors, points

    def match_and_homography(self, pts_src, des_src, pts_dst, des_dst):
        if des_src is None or des_dst is None or len(des_src) < 2 or len(des_dst) < 2:
            return None

        d1 = torch.from_numpy(des_dst).to(self.device)
        d2 = torch.from_numpy(des_src).to(self.device)

        dists = torch.cdist(d1, d2)
        vals, indices = torch.topk(dists, k=2, dim=1, largest=False)

        ratio_mask = vals[:, 0] < (self.ratio_test * vals[:, 1])
        if not torch.any(ratio_mask):
            del d1, d2, dists, vals, indices, ratio_mask
            return None

        idx_dst = torch.nonzero(ratio_mask).squeeze(1)
        idx_src = indices[ratio_mask, 0]

        if len(idx_dst) < self.min_inliers:
            del d1, d2, dists, vals, indices, ratio_mask, idx_dst, idx_src
            return None

        p_src = torch.from_numpy(pts_src).to(self.device)[idx_src]
        p_dst = torch.from_numpy(pts_dst).to(self.device)[idx_dst]

        dx = p_src[:, 0] - p_dst[:, 0]
        dy = p_src[:, 1] - p_dst[:, 1]

        diff_x = torch.abs(dx.unsqueeze(0) - dx.unsqueeze(1))
        diff_y = torch.abs(dy.unsqueeze(0) - dy.unsqueeze(1))

        tolerance = 4.0
        inlier_mask = (diff_x <= tolerance) & (diff_y <= tolerance)
        inlier_counts = torch.sum(inlier_mask, dim=1)

        best_idx = torch.argmax(inlier_counts)
        best_inliers = int(inlier_counts[best_idx].item())

        if best_inliers < self.min_inliers:
            del d1, d2, dists, vals, indices, ratio_mask, idx_dst, idx_src
            del p_src, p_dst, dx, dy, diff_x, diff_y, inlier_mask, inlier_counts, best_idx
            return None

        best_mask = inlier_mask[best_idx]
        best_dx = torch.mean(dx[best_mask]).item()
        best_dy = torch.mean(dy[best_mask]).item()

        H = np.array(
            [
                [1.0, 0.0, best_dx],
                [0.0, 1.0, best_dy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        del d1, d2, dists, vals, indices, ratio_mask, idx_dst, idx_src
        del p_src, p_dst, dx, dy, diff_x, diff_y, inlier_mask, inlier_counts, best_idx, best_mask
        return H, best_inliers


class MSTStitcher:
    def __init__(self, patches_dir: Path):
        self.patches_dir = patches_dir
        self.matcher = PyTorchGPU_Matcher(ratio_test=0.85, min_inliers=4)

    def _load_patches(self) -> Dict[int, np.ndarray]:
        # 🚀 FIX: Grabs all PNGs regardless of naming prefix
        patch_paths = sorted(self.patches_dir.glob("*.png"), key=extract_patch_number)
        images: Dict[int, np.ndarray] = {}
        for patch_path in patch_paths:
            image = cv2.imread(str(patch_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Failed to read patch image: {patch_path}")
            images[extract_patch_number(patch_path)] = image
        return images

    def _build_rotation_features(self, images: Dict[int, np.ndarray]):
        features = {}
        for patch_id, image in images.items():
            features[patch_id] = {}
            for angle in ROTATIONS:
                rotated_image = rotate_image(image, angle)
                descriptors, points = self.matcher.detect(rotated_image)
                features[patch_id][angle] = {
                    "img": rotated_image,
                    "des": descriptors,
                    "pts": points,
                }
        return features

    def stitch(self, out_img: Path) -> None:
        images = self._load_patches()
        if not images:
            raise ValueError("No patches found.")
            
        # 🚀 FIX: Dynamically finds the root anchor instead of hardcoding 0
        root_id = min(images.keys())

        features = self._build_rotation_features(images)
        patch_ids = sorted(features.keys())
        candidate_pairs = list(itertools.combinations(patch_ids, 2))
        graph: Dict[int, List[EdgeHypothesis]] = {patch_id: [] for patch_id in patch_ids}

        for patch_a, patch_b in candidate_pairs:
            best_candidate: Optional[EdgeHypothesis] = None
            angle_a = 0
            des_a = features[patch_a][angle_a]["des"]
            pts_a = features[patch_a][angle_a]["pts"]

            for angle_b in ROTATIONS:
                des_b = features[patch_b][angle_b]["des"]
                pts_b = features[patch_b][angle_b]["pts"]
                result = self.matcher.match_and_homography(pts_a, des_a, pts_b, des_b)

                if result is None:
                    continue

                H_b_to_a, inliers = result
                candidate = EdgeHypothesis(patch_a, patch_b, angle_a, angle_b, inliers, H_b_to_a)
                if best_candidate is None or candidate.inliers > best_candidate.inliers:
                    best_candidate = candidate

            if best_candidate is None:
                continue

            graph[best_candidate.src].append(best_candidate)
            try:
                H_a_to_b = np.linalg.inv(best_candidate.H_dst_to_src)
                reverse_candidate = EdgeHypothesis(
                    best_candidate.dst,
                    best_candidate.src,
                    best_candidate.dst_angle,
                    best_candidate.src_angle,
                    best_candidate.inliers,
                    H_a_to_b,
                )
                graph[best_candidate.dst].append(reverse_candidate)
            except np.linalg.LinAlgError:
                pass

        # 🚀 FIX: Initialize with root_id dynamically
        placed: Dict[int, Dict[str, object]] = {
            root_id: {"angle": 0, "H": np.eye(3, dtype=np.float64), "parent": -1, "inliers": 0}
        }
        visited: Set[int] = {root_id}
        priority_queue: List[Tuple[int, int, EdgeHypothesis]] = []

        for edge in graph[root_id]:
            heapq.heappush(priority_queue, (-edge.inliers, edge.dst, edge))

        while priority_queue and len(visited) < len(images):
            _, dst, edge = heapq.heappop(priority_queue)
            if dst in visited or edge.src not in visited:
                continue

            src_state = placed[edge.src]
            fixed_src_angle = int(src_state["angle"])
            delta = (fixed_src_angle - edge.src_angle) % 360
            fixed_dst_angle = (edge.dst_angle + delta) % 360

            H_src_global = src_state["H"]
            pts_src = features[edge.src][fixed_src_angle]["pts"]
            des_src = features[edge.src][fixed_src_angle]["des"]
            pts_dst = features[edge.dst][fixed_dst_angle]["pts"]
            des_dst = features[edge.dst][fixed_dst_angle]["des"]

            rematch = self.matcher.match_and_homography(pts_src, des_src, pts_dst, des_dst)
            if rematch is None:
                continue

            H_dst_to_src, inliers = rematch
            H_dst_global = H_src_global @ H_dst_to_src

            placed[dst] = {
                "angle": fixed_dst_angle,
                "H": H_dst_global,
                "parent": edge.src,
                "inliers": int(inliers),
            }
            visited.add(dst)

            for next_edge in graph[dst]:
                if next_edge.dst not in visited:
                    heapq.heappush(priority_queue, (-next_edge.inliers, next_edge.dst, next_edge))

        missing = sorted(set(images.keys()) - visited)
        if missing:
            for index, patch_id in enumerate(missing, 1):
                tx = (index % 20) * images[patch_id].shape[1]
                ty = (index // 20) * images[patch_id].shape[0]
                H = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
                placed[patch_id] = {"angle": 0, "H": H, "parent": -1, "inliers": 0}

        corners = []
        for patch_id, state in placed.items():
            H = state["H"]
            image = features[patch_id][state["angle"]]["img"]
            image_height, image_width = image.shape[:2]
            pts = np.array(
                [[0, 0], [image_width, 0], [image_width, image_height], [0, image_height]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            corners.append(cv2.perspectiveTransform(pts, H).reshape(-1, 2))

        all_points = np.concatenate(corners, axis=0)
        min_xy = np.floor(all_points.min(axis=0)).astype(int)
        max_xy = np.ceil(all_points.max(axis=0)).astype(int)

        canvas_width = int(max_xy[0] - min_xy[0])
        canvas_height = int(max_xy[1] - min_xy[1])
        shift = np.array(
            [[1, 0, -min_xy[0]], [0, 1, -min_xy[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        draw_order = sorted(placed.items(), key=lambda item: item[1]["inliers"])
        for patch_id, state in draw_order:
            image = features[patch_id][state["angle"]]["img"]
            H = shift @ state["H"]
            warped = cv2.warpPerspective(image, H, (canvas_width, canvas_height))
            mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
            canvas[mask] = warped[mask]
            del warped, mask

        out_img.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_img), canvas):
            raise IOError(f"Failed to save stitched image to: {out_img}")

        del canvas, corners, all_points, placed, visited, priority_queue, graph, features, images
        aggressive_cleanup()


def stitch_map(patches_dir: str, output_path: str) -> str:
    stitcher = MSTStitcher(Path(patches_dir))
    stitcher.stitch(Path(output_path))
    del stitcher
    aggressive_cleanup()
    return output_path


def normalize_columns(df: pd.DataFrame) -> Dict[str, str]:
    lowered = {col.lower().strip(): col for col in df.columns}

    def find_column(candidates: Iterable[str]) -> str:
        for candidate in candidates:
            candidate_norm = candidate.lower().strip()
            if candidate_norm in lowered:
                return lowered[candidate_norm]
        raise KeyError(f"Missing required column. Tried: {list(candidates)}")

    return {
        "question_id": find_column(["question_id", "id", "question_num", "question_number"]),
        "question": find_column(["question", "prompt", "query"]),
        "option_1": find_column(["option_1", "option1", "a", "choice_1", "answer_1"]),
        "option_2": find_column(["option_2", "option2", "b", "choice_2", "answer_2"]),
        "option_3": find_column(["option_3", "option3", "c", "choice_3", "answer_3"]),
        "option_4": find_column(["option_4", "option4", "d", "choice_4", "answer_4"]),
    }


def build_prompt(question: str, options: List[str]) -> str:
    return (
        "You are answering a multiple-choice question about a stitched map image.\n"
        "Select the single best answer based only on the provided map.\n"
        "Return ONLY one character: 1, 2, 3, 4, or 5.\n"
        "If the answer cannot be determined confidently from the image, return 5.\n\n"
        f"Question: {question}\n"
        f"1. {options[0]}\n"
        f"2. {options[1]}\n"
        f"3. {options[2]}\n"
        f"4. {options[3]}\n"
        "Final answer:"
    )


def sanitize_answer(raw_output: str) -> str:
    cleaned = raw_output.strip()
    if cleaned in {"1", "2", "3", "4"}:
        return cleaned
    return "5"


def load_quantized_model(model_dir: str):
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=quantization_config,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)

    return model, processor


def run_inference(args: argparse.Namespace) -> None:
    # 🚀 FIX: Handles both "images" (TA standard) and "patches" folder naming
    patches_dir = os.path.join(args.test_dir, "images")
    if not os.path.isdir(patches_dir):
        patches_dir = os.path.join(args.test_dir, "patches")

    test_csv_path = os.path.join(args.test_dir, "test.csv")

    if not os.path.isdir(patches_dir):
        raise FileNotFoundError(f"Directory not found: {patches_dir}")
    if not os.path.isfile(test_csv_path):
        raise FileNotFoundError(f"CSV file not found: {test_csv_path}")
    if not os.path.isdir(LOCAL_MODEL_DIR):
        raise FileNotFoundError(f"Local model directory not found: {LOCAL_MODEL_DIR}")

    stitched_map_path = stitch_map(patches_dir, STITCHED_MAP_PATH)
    aggressive_cleanup()

    model, processor = load_quantized_model(LOCAL_MODEL_DIR)
    aggressive_cleanup()

    test_df = pd.read_csv(test_csv_path)
    columns = normalize_columns(test_df)
    submissions: List[Dict[str, object]] = []

    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Answering questions"):
        messages = None
        text = None
        image_inputs = None
        video_inputs = None
        inputs = None
        generated_ids = None
        generated_trimmed_ids = None
        generated_text = None
        raw_answer = None

        try:
            question = str(row[columns["question"]]).strip()
            options = [
                str(row[columns["option_1"]]).strip(),
                str(row[columns["option_2"]]).strip(),
                str(row[columns["option_3"]]).strip(),
                str(row[columns["option_4"]]).strip(),
            ]
            prompt = build_prompt(question, options)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": stitched_map_path,
                            "max_pixels": 1024 * 1024,
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ]

            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=8,
                    do_sample=False,
                )

            generated_trimmed_ids = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            generated_text = processor.batch_decode(
                generated_trimmed_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            raw_answer = generated_text[0].strip()
            answer = sanitize_answer(raw_answer)

            submissions.append(
                {
                    "id": row[columns["question_id"]],
                    "question_num": row[columns["question_id"]],
                    "option": answer,
                }
            )
        finally:
            del messages, text, image_inputs, video_inputs, inputs
            del generated_ids, generated_trimmed_ids, generated_text, raw_answer
            aggressive_cleanup()

    submission_df = pd.DataFrame(submissions, columns=["id", "question_num", "option"])
    submission_df.to_csv(SUBMISSION_PATH, index=False)

    del model, processor, test_df, submission_df, submissions
    aggressive_cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stitched-map VLM inference.")
    parser.add_argument(
        "--test_dir",
        required=True,
        help="Path to the test directory containing images/ and test.csv.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())