"""Grounding DINO text detection and SAM 2.1 masks for the shared segmentation API."""

from dataclasses import dataclass

import numpy as np
import torch
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor


@dataclass
class RgbPicture:
    rgb: np.ndarray

    @property
    def h(self):
        return self.rgb.shape[0]

    @property
    def w(self):
        return self.rgb.shape[1]

    @property
    def nbytes(self):
        return self.rgb.nbytes


class GroundedSam2:
    bf16_values = 0

    def __init__(self, detector, segmenter):
        self.gpu_name = torch.cuda.get_device_name()
        self.detector_processor = AutoProcessor.from_pretrained(detector, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector, local_files_only=True
        ).cuda().eval()
        self.segmenter_processor = Sam2Processor.from_pretrained(segmenter, local_files_only=True)
        self.segmenter = Sam2Model.from_pretrained(segmenter, local_files_only=True).cuda().eval()

    @staticmethod
    def encode(rgb):
        return RgbPicture(rgb.copy() if not rgb.flags.writeable else rgb)

    def _masks(self, image, *, boxes=None, points=None, labels=None, multimask=False):
        prompts = {}
        if boxes is not None:
            prompts["input_boxes"] = [boxes]
        if points is not None:
            prompts.update(input_points=[[points]], input_labels=[[labels]])
        inputs = self.segmenter_processor(images=image.rgb, **prompts, return_tensors="pt").to("cuda")
        result = self.segmenter(**inputs, multimask_output=multimask)
        masks = self.segmenter_processor.post_process_masks(result.pred_masks.cpu(), inputs.original_sizes.cpu())[0]
        return masks.reshape(-1, image.h, image.w).numpy(), result.iou_scores.flatten().cpu().tolist()

    @torch.inference_mode()
    def by_text(self, image, text, max_masks, min_score):
        prompt = text.strip().rstrip(".") + "."
        inputs = self.detector_processor(images=image.rgb, text=prompt, return_tensors="pt").to("cuda")
        detections = self.detector_processor.post_process_grounded_object_detection(
            self.detector(**inputs), inputs.input_ids, threshold=max(0.25, min_score), text_threshold=0.2,
            target_sizes=[(image.h, image.w)],
        )[0]
        boxes, scores = detections["boxes"], detections["scores"]
        keep = nms(boxes, scores, 0.5)[:max_masks]
        if not keep.numel():
            return []
        boxes = boxes[keep].clamp(min=0)
        boxes[:, 0::2].clamp_(max=image.w - 1)
        boxes[:, 1::2].clamp_(max=image.h - 1)
        # Process a few prompts at a time to bound decoder activation memory.
        found = []
        for box_batch, score_batch in zip(boxes.split(4), scores[keep].split(4)):
            masks, _ = self._masks(image, boxes=box_batch.tolist())
            found.extend(zip(masks, score_batch.tolist()))
        return found

    @torch.inference_mode()
    def by_prompt(self, image, points, labels, box, multimask, max_masks, min_score):
        masks, scores = self._masks(image, points=points, labels=labels,
                                    boxes=[box] if box is not None else None, multimask=multimask)
        found = [(mask, score) for mask, score in zip(masks, scores) if score >= min_score]
        return sorted(found, key=lambda item: item[1], reverse=True)[:max_masks]

    def warm_up(self):
        image = self.encode(np.zeros((256, 256, 3), dtype=np.uint8))
        self.by_text(image, "cup", 2, 0.0)
        self.by_prompt(image, [[128, 128]], [1], [64, 64, 192, 192], False, 1, 0.0)
