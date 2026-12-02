"""Fine-tuned EchoPed-SAM3 loading, frame inference and video segmentation."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from echoped_settings import SAM3_CODE_PATH, CONFIG_PATH, CHECKPOINT_PATH, resolve_project_path
from area_length_method import get_major_axis_length

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Add the bundled SAM3 source directory to the import path.
if SAM3_CODE_PATH and SAM3_CODE_PATH not in sys.path:
    sys.path.insert(0, SAM3_CODE_PATH)

try:
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import (
        Datapoint,
        Image as SAMImage,
        FindQueryLoaded,
        InferenceMetadata,
    )
except Exception as exc:  # pragma: no cover - Provide a clear error if SAM3 is unavailable
    raise RuntimeError(
        "Failed to import SAM3. Check SAM3_CODE_PATH. Current path: "
        f"{SAM3_CODE_PATH}\nOriginal error: {exc}"
    ) from exc

_MODEL_CACHE: Optional[Any] = None


def setup_model(config_path: str = CONFIG_PATH, checkpoint_path: str = CHECKPOINT_PATH):
    """Load only the complete fine-tuned EchoPed weights, without base SAM3 weights."""
    try:
        register_omegaconf_resolvers()
    except Exception:
        pass

    config_path = resolve_project_path(config_path)
    checkpoint_path = resolve_project_path(checkpoint_path)
    config_dir = os.path.dirname(config_path)
    config_name = os.path.basename(config_path)

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Fine-tuned EchoPed checkpoint not found: {checkpoint_path}. "
            "Place the complete checkpoint at weight/EchoPed-SAM3.pt, "
            "or set ECHOPED_CHECKPOINT_PATH."
        )

    print(f"[SAM3] Device: {DEVICE}")
    print(f"[SAM3] Loading config: {config_path}")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name)

    # The text encoder still requires the BPE vocabulary, which is not a model checkpoint.
    bpe_path = Path(resolve_project_path(cfg.trainer.model.bpe_path))
    if not bpe_path.is_file() and cfg.trainer.model.bpe_path == "sam3_code/assets/bpe_simple_vocab_16e6.txt.gz":
        # Support both common SAM3 assets directory layouts.
        for candidate in (
            Path(SAM3_CODE_PATH) / "assets" / bpe_path.name,
            Path(SAM3_CODE_PATH) / "sam3" / "assets" / bpe_path.name,
        ):
            if candidate.is_file():
                bpe_path = candidate.resolve()
                break
    if not bpe_path.is_file():
        raise FileNotFoundError(f"BPE vocabulary not found: {bpe_path}. Check bpe_path in config.yaml.")
    cfg.trainer.model.bpe_path = str(bpe_path)

    # Build the architecture without loading sam3.pt or downloading base weights from Hugging Face.
    cfg.trainer.model.checkpoint_path = None
    cfg.trainer.model.load_from_HF = False
    cfg.trainer.model.device = DEVICE
    print("[SAM3] Building model architecture (no pretrained weights)...")
    model = instantiate(cfg.trainer.model)

    # Accept either a training checkpoint with a model field or a raw state_dict.
    print(f"[SAM3] Loading fine-tuned checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]

    # Reject missing weights rather than silently retaining random parameters.
    try:
        model.load_state_dict(ckpt, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "The fine-tuned EchoPed weights do not fully match the model architecture. "
            "A complete, matching state_dict is required. Check missing/unexpected keys or shape mismatches."
            f"\nOriginal error: {exc}"
        ) from exc
    del ckpt

    model.to(DEVICE)
    model.eval()
    print("[SAM3] All model weights loaded successfully. Ready for inference.")
    return model


def get_model():
    """Cache the model to avoid reloading the checkpoint during the same session."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = setup_model(CONFIG_PATH, CHECKPOINT_PATH)
    return _MODEL_CACHE


def preprocess_frame(frame: np.ndarray, input_size: int = 1008) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Convert a BGR frame to a SAM3 input tensor and return the original (h, w)."""
    image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    w, h = image_pil.size
    image_resized = image_pil.resize((input_size, input_size), resample=Image.BILINEAR)
    image_np = np.array(image_resized)
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0

    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    image_normalized = (image_tensor - mean) / std

    return image_normalized, (h, w)


def run_inference(
    model: Any,
    image_tensor: torch.Tensor,
    original_size: Tuple[int, int],
    prompt_text: str = "left_ventricle",
):
    """Run SAM3 segmentation inference on a single frame."""
    h, w = original_size
    find_query = FindQueryLoaded(
        query_text=prompt_text,
        image_id=0,
        object_ids_output=[],
        is_exhaustive=True,
        inference_metadata=InferenceMetadata(
            coco_image_id=0,
            original_image_id=0,
            original_category_id=0,
            original_size=(h, w),
            object_id=0,
            frame_index=0,
        ),
    )
    image_obj = SAMImage(data=image_tensor, objects=[], size=(1008, 1008))
    datapoint = Datapoint(find_queries=[find_query], images=[image_obj], raw_images=None)
    batch_dict = collate_fn_api([datapoint], dict_key="all")
    batch_input = batch_dict["all"]

    if hasattr(batch_input, "img_batch"):
        batch_input.img_batch = batch_input.img_batch.to(DEVICE)

    for stage in batch_input.find_inputs:
        stage.input_boxes = stage.input_boxes.to(DEVICE)
        stage.input_boxes_mask = stage.input_boxes_mask.to(DEVICE)
        stage.input_boxes_label = stage.input_boxes_label.to(DEVICE)
        stage.input_points = stage.input_points.to(DEVICE)
        stage.input_points_mask = stage.input_points_mask.to(DEVICE)
        stage.img_ids = stage.img_ids.to(DEVICE)

    with torch.no_grad():
        outputs = model(batch_input)

    return outputs


def _extract_best_mask(outputs: Any, original_size: Tuple[int, int], min_score: float = 0.4) -> Optional[np.ndarray]:
    """Extract the highest-scoring mask from supported SAM3 output structures."""
    try:
        output = outputs[0]
        if "find_stages" in output:
            last_stage = output["find_stages"][-1]
            if isinstance(last_stage, list):
                pred_logits = last_stage[0]["pred_logits"]
                pred_masks = last_stage[0]["pred_masks"]
            else:
                pred_logits = last_stage["pred_logits"][0]
                pred_masks = last_stage["pred_masks"][0]
        elif "pred_logits" in output:
            pred_logits = output["pred_logits"]
            pred_masks = output["pred_masks"]
        else:
            return None

        if pred_logits.dim() == 3 and pred_logits.shape[0] == 1:
            pred_logits = pred_logits.squeeze(0)
            pred_masks = pred_masks.squeeze(0)

        if pred_logits.shape[-1] == 1:
            scores = torch.sigmoid(pred_logits).squeeze(-1)
        else:
            scores = torch.softmax(pred_logits, dim=-1)[:, 0]

        best_idx = torch.argmax(scores)
        best_score = float(scores[best_idx].detach().cpu().item())
        if best_score <= min_score:
            return None

        best_mask = pred_masks[best_idx]
        mask = best_mask.detach().cpu().numpy()
        h, w = original_size
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        return mask_resized > 0
    except Exception:
        traceback.print_exc()
        return None


def process_video(
    video_path: str,
    model: Any,
    view_type: str,
    output_video_path: Optional[str] = None,
    prompt_text: str = "left_ventricle",
    min_score: float = 0.4,
) -> Tuple[List[float], List[float], List[np.ndarray]]:
    """Return per-frame areas, major-axis lengths, and frames with mask overlays."""
    video_path = str(video_path)
    print(f"Processing {view_type}: {os.path.basename(video_path)}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_video_path:
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    areas: List[float] = []
    lengths: List[float] = []
    masked_frames: List[np.ndarray] = []

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image_tensor, original_size = preprocess_frame(frame)
        outputs = run_inference(model, image_tensor, original_size, prompt_text=prompt_text)
        mask_binary = _extract_best_mask(outputs, original_size, min_score=min_score)

        if mask_binary is None:
            areas.append(0.0)
            lengths.append(0.0)
            if writer:
                writer.write(frame)
            masked_frames.append(frame)
        else:
            area = float(np.sum(mask_binary))
            length = get_major_axis_length(mask_binary)
            areas.append(area)
            lengths.append(length)

            overlay = frame.copy()
            overlay[mask_binary] = [0, 0, 255]  # Red mask
            frame_with_mask = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
            if writer:
                writer.write(frame_with_mask)
            masked_frames.append(frame_with_mask)

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  [{view_type}] processed {frame_idx} frames...")

    cap.release()
    if writer:
        writer.release()

    print(f"  [{view_type}] done. Frames: {len(areas)}")
    return areas, lengths, masked_frames
