import io
import os
import gc
import json
import tempfile
import contextlib
import numpy as np
import torch
import torchvision.transforms.functional as TF
import torch.nn.functional as F_nn
import cv2
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image
from transformers import (
    AutoTokenizer,
    Sam2Model,
    Sam2Processor,
    Sam3Model,
)

# 1. Initialize FastAPI app
app = FastAPI()

# 2. Load model and tokenizer at startup
model_name = "facebook/sam3"
sam2_model_name = "facebook/sam2.1-hiera-large"
compatible_tokenizer_name = "openai/clip-vit-base-patch32"
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)
model_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
sam2_model_dtype = torch.float16 if device.type == "cuda" else torch.float32
mask_threshold = 0.5
# Sam3 expects square inputs that match its rope grid (1008x1008 -> 72x72 patches).
# Using smaller custom sizes breaks positional embeddings, so keep this at 1008.
max_image_side = 1008
max_masks_to_render = 40  # cap the number of masks we visualize to save memory
mask_chunk_size = 4  # number of masks to upscale at a time

print("Loading model... This may take a while.")
model = (
    Sam3Model.from_pretrained(model_name, torch_dtype=model_dtype)
    .to(device)
    .eval()
)
tokenizer = AutoTokenizer.from_pretrained(compatible_tokenizer_name)
sam2_model = None
sam2_processor = None
print("Model and tokenizer loaded successfully.")


def get_sam2_components():
    """
    Lazy-load SAM2 to avoid paying the startup cost unless requested.
    """
    global sam2_model, sam2_processor
    if sam2_model is None or sam2_processor is None:
        print("Loading SAM2 model... This may take a while.")
        sam2_processor = Sam2Processor.from_pretrained(sam2_model_name)
        sam2_model = (
            Sam2Model.from_pretrained(sam2_model_name, torch_dtype=sam2_model_dtype)
            .to(device)
            .eval()
        )
        print("SAM2 model loaded.")
    return sam2_model, sam2_processor

# --- Manual Image Preprocessing Function ---
def preprocess_image(image: Image.Image, max_side: int = max_image_side) -> torch.Tensor:
    """
    Manually preprocesses a PIL image to match the requirements of the Sam3Model.
    Sam3 expects a square 1008x1008 tensor; resizing to other sizes breaks rope shapes.
    """
    image = image.copy().resize((max_side, max_side), Image.Resampling.BILINEAR)

    image_tensor = TF.to_tensor(image)

    # Normalize with mean and std
    mean = torch.tensor([0.5, 0.5, 0.5], dtype=model_dtype).view(-1, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], dtype=model_dtype).view(-1, 1, 1)
    normalized_tensor = TF.normalize(image_tensor.to(model_dtype), mean=mean, std=std)

    return normalized_tensor

def overlay_masks_pil(image: Image.Image, masks: torch.Tensor) -> Image.Image:
    """
    Lightweight mask overlay using PIL to avoid matplotlib overhead.
    Expects masks as a boolean tensor on CPU shaped (num_masks, H, W).
    """
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))

    rng = np.random.default_rng()
    for mask in masks:
        if mask.sum() == 0:
            continue
        color = tuple(rng.integers(0, 255, size=3).tolist()) + (160,)
        mask_img = Image.fromarray((mask.numpy().astype(np.uint8) * 255), mode="L")
        color_img = Image.new("RGBA", base.size, color)
        overlay = Image.composite(color_img, overlay, mask_img)

    return Image.alpha_composite(base, overlay)

def run_sam_on_pil(
    image: Image.Image,
    prompt: str,
    mask_thr: float,
    max_masks: int,
    box_payload: dict | None = None,
) -> Image.Image:
    """
    Shared SAM3 inference for a single PIL image. Returns a PIL image with masks overlaid.
    """
    pixel_values = preprocess_image(image).unsqueeze(0).to(device)
    box_inputs = {}
    if box_payload:
        # box_payload = {"boxes": [{"x0":..,"y0":..,"x1":..,"y1":..,"label":0|1}], "orig_w": int, "orig_h": int}
        # SAM3 expects boxes in normalized (cx, cy, w, h) format with values in [0, 1].
        orig_w = max(1, int(box_payload.get("orig_w", image.width)))
        orig_h = max(1, int(box_payload.get("orig_h", image.height)))
        bxs = box_payload.get("boxes", [])
        scaled_boxes = []
        box_labels = []
        for b in bxs:
            x0 = float(b["x0"]) / orig_w
            y0 = float(b["y0"]) / orig_h
            x1 = float(b["x1"]) / orig_w
            y1 = float(b["y1"]) / orig_h
            # Clamp to image bounds to avoid NaNs and convert to center/width/height.
            x0, y0 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0))
            x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            w = abs(x1 - x0)
            h = abs(y1 - y0)
            if w <= 0.0 or h <= 0.0:
                continue
            scaled_boxes.append([cx, cy, w, h])
            box_labels.append(int(b.get("label", 1)))
        if scaled_boxes:
            boxes_tensor = torch.tensor([scaled_boxes], dtype=torch.float32, device=device)
            boxes_labels_tensor = torch.tensor([box_labels], dtype=torch.int64, device=device)
            box_inputs = {"input_boxes": boxes_tensor, "input_boxes_labels": boxes_labels_tensor}
    
    # Tokenize the text
    text_inputs = tokenizer(text=[prompt], return_tensors="pt", padding=True)

    inputs = {
        "pixel_values": pixel_values,
        "input_ids": text_inputs.input_ids.to(device),
        "attention_mask": text_inputs.attention_mask.to(device),
        **box_inputs,
    }

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=model_dtype)
        if device.type in ("cuda", "mps")
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        outputs = model(**inputs)

    original_size = image.size[::-1]  # (height, width)

    pred_masks = outputs.pred_masks[0]
    limited_masks = pred_masks[: max_masks]
    mask_chunks = []
    for start in range(0, limited_masks.shape[0], mask_chunk_size):
        chunk = limited_masks[start : start + mask_chunk_size].unsqueeze(1)
        upscaled = F_nn.interpolate(
            chunk,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        mask_chunks.append((torch.sigmoid(upscaled) > mask_thr).cpu())

    masks = torch.cat(mask_chunks, dim=0) if mask_chunks else torch.empty((0,) + original_size)

    segmented = overlay_masks_pil(image, masks)

    del pixel_values, text_inputs, inputs, outputs, pred_masks, limited_masks, mask_chunks, masks
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return segmented


def run_sam2_on_pil(
    image: Image.Image,
    mask_thr: float,
    max_masks: int,
    points_payload: dict | None = None,
) -> Image.Image:
    """
    Run SAM2 on a single PIL image using point prompts.
    """
    sam2, processor = get_sam2_components()

    points = []
    labels = []
    if points_payload:
        for p in points_payload.get("points", []):
            points.append([float(p["x"]), float(p["y"])])
            labels.append(1 if int(p.get("label", 1)) > 0 else 0)

    # Ensure at least one positive point to avoid runtime errors.
    if not points:
        points = [[image.width / 2.0, image.height / 2.0]]
        labels = [1]

    inputs = processor(
        images=image,
        input_points=[[points]],  # [batch, objects, num_points, 2]
        input_labels=[[labels]],  # [batch, objects, num_points]
        return_tensors="pt",
    )
    tensor_inputs = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if k == "pixel_values":
                target_dtype = sam2_model_dtype
                # MPS prefers float32 for stability.
                if device.type == "mps":
                    target_dtype = torch.float32
                tensor_inputs[k] = v.to(device=device, dtype=target_dtype)
            else:
                tensor_inputs[k] = v.to(device=device)
        else:
            tensor_inputs[k] = v
    inputs = tensor_inputs

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=sam2_model_dtype)
        if device.type == "cuda" and sam2_model_dtype == torch.float16
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        outputs = sam2(**inputs)

    processed_masks = processor.post_process_masks(
        outputs.pred_masks,
        inputs["original_sizes"],
        mask_threshold=mask_thr,
        binarize=False,
    )[0]

    # processed_masks shape: (objects, num_masks, H, W)
    flat_masks = processed_masks.reshape(-1, processed_masks.shape[-2], processed_masks.shape[-1])
    limited_masks = flat_masks[: max_masks]
    boolean_masks = (limited_masks > mask_thr).cpu()

    segmented = overlay_masks_pil(image, boolean_masks)

    del inputs, outputs, processed_masks, flat_masks, limited_masks, boolean_masks
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return segmented

@app.post("/api/segment")
async def segment_image(
    file: UploadFile = File(...),
    text_prompt: str = Form("a cat"),
    media_kind: str = Form("image"),  # image | video
    model_kind: str = Form("sam3"),  # sam3 | sam2
    mask_thr: float = Form(mask_threshold),
    max_masks: int = Form(max_masks_to_render),
    frame_stride: int = Form(1),
    max_frames: int = Form(120),
    boxes_json: str = Form(None),
    points_json: str = Form(None),
):
    contents = await file.read()

    # Prompt: user text or default "everything"
    prompt = text_prompt if text_prompt else "everything"
    model_kind = (model_kind or "sam3").lower()
    if model_kind not in ("sam3", "sam2"):
        return StreamingResponse(
            io.BytesIO(b"Unsupported model_kind"),
            status_code=400,
            media_type="text/plain",
        )

    box_payload = None
    if boxes_json:
        try:
            box_payload = json.loads(boxes_json)
        except Exception:
            box_payload = None
    points_payload = None
    if points_json:
        try:
            points_payload = json.loads(points_json)
        except Exception:
            points_payload = None

    if media_kind == "video":
        if model_kind != "sam3":
            return StreamingResponse(
                io.BytesIO(b"SAM2 video mode is not supported; please switch to SAM3."),
                status_code=400,
                media_type="text/plain",
            )
        # Write to a temp file for OpenCV decoding
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename or "")[1] or ".mp4") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        frames_out = []
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_idx = 0
        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break
                if frame_idx % max(1, int(frame_stride)) != 0:
                    frame_idx += 1
                    continue
                if len(frames_out) >= max_frames:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(rgb)
                segmented = run_sam_on_pil(
                    pil_frame,
                    prompt,
                    mask_thr,
                    max_masks,
                    None,
                )
                frames_out.append(cv2.cvtColor(np.array(segmented.convert("RGB")), cv2.COLOR_RGB2BGR))
                frame_idx += 1
        finally:
            cap.release()
            os.remove(tmp_path)

        if not frames_out:
            return StreamingResponse(io.BytesIO(b"No frames processed"), status_code=400, media_type="text/plain")

        height, width, _ = frames_out[0].shape
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out_tmp:
            out_path = out_tmp.name

        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        for f in frames_out:
            writer.write(f)
        writer.release()

        with open(out_path, "rb") as f:
            video_bytes = f.read()
        os.remove(out_path)

        return StreamingResponse(io.BytesIO(video_bytes), media_type="video/mp4")

    # Default: image path
    input_image = Image.open(io.BytesIO(contents)).convert("RGB")
    if model_kind == "sam2":
        segmented = run_sam2_on_pil(
            input_image,
            mask_thr,
            max_masks,
            points_payload,
        )
    else:
        segmented = run_sam_on_pil(
            input_image,
            prompt,
            mask_thr,
            max_masks,
            box_payload if model_kind == "sam3" else None,
        )

    buf = io.BytesIO()
    segmented.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

# Add a root endpoint to serve the frontend
@app.get("/")
async def read_index():
    return FileResponse("frontend/index.html")
