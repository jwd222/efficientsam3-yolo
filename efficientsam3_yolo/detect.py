import os
import sys
import argparse
from pathlib import Path

import torch
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from efficientsam3_yolo.config import load_config
from efficientsam3_yolo.detector.model import EfficientSAM3YOLO
from efficientsam3_yolo.utils.visualization import draw_detections


def safe_torch_load(path, map_location="cpu"):
    # weights_only=False required: merged SAM3 checkpoint contains non-tensor config objects
    # TODO: extract backbone-only weights to enable weights_only=True (CVE-2025-32772 class)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    return ckpt


class VideoDetector:
    """
    Video/image inference wrapper.

    Usage:
        detector = VideoDetector(config_path, weights_path)
        dets = detector.detect_image("frame.jpg")
        detector.detect_video("drone_feed.mp4", output="output.mp4")
        detector.detect_video(0)  # camera index
    """

    def __init__(self, config_path=None, weights_path=None, device=None):
        self.config = load_config(config_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_cfg = self.config["model"]
        self.img_size = model_cfg["input_size"]
        self.mean = np.array(model_cfg["preprocess"]["mean"]).reshape(1, 1, 3)
        self.std = np.array(model_cfg["preprocess"]["std"]).reshape(1, 1, 3)

        self.model = EfficientSAM3YOLO.from_config(self.config)
        self.model.to(self.device)

        if weights_path is not None:
            self.load_weights(weights_path)

        self.model.eval()

    def load_weights(self, weights_path):
        ckpt = safe_torch_load(weights_path, map_location=self.device)
        if "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
        self.model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weights from {weights_path}")

    def preprocess(self, img):
        if isinstance(img, Image.Image):
            img = np.array(img.convert("RGB"))
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img).unsqueeze(0).to(self.device)

    def detect_image(self, image_path, output_path=None, conf_threshold=None):
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_shape = img_bgr.shape[:2]

        tensor = self.preprocess(img_rgb)
        detections = self.model.predict(tensor, img_shape=orig_shape)[0]

        if conf_threshold is not None:
            detections = [d for d in detections if d["score"] >= conf_threshold]

        annotated = draw_detections(img_bgr, detections)

        if output_path:
            cv2.imwrite(output_path, annotated)

        return detections, annotated

    def detect_video(self, source, output=None, conf_threshold=None):
        if isinstance(source, int):
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(str(source))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        writer = None
        if output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(output, fourcc, fps, (w, h))

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or float("inf")
        pbar = tqdm(total=total, desc="Detecting")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            orig_shape = frame.shape[:2]
            tensor = self.preprocess(img_rgb)
            detections = self.model.predict(tensor, img_shape=orig_shape)[0]

            if conf_threshold is not None:
                detections = [d for d in detections if d["score"] >= conf_threshold]

            annotated = draw_detections(frame, detections)

            if writer:
                writer.write(annotated)

            pbar.update(1)

        pbar.close()
        cap.release()
        if writer:
            writer.release()

        if output:
            print(f"Saved video to {output}")


def main():
    parser = argparse.ArgumentParser(description="Detect with EfficientSAM3-YOLO")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="Image path, video path, or camera index")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--conf", type=float, default=None)
    args = parser.parse_args()

    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    detector = VideoDetector(config_path=args.config, weights_path=args.weights)

    if isinstance(source, int):
        detector.detect_video(source, output=args.output, conf_threshold=args.conf)
    elif source.endswith((".mp4", ".avi", ".mov", ".mkv")):
        detector.detect_video(source, output=args.output, conf_threshold=args.conf)
    else:
        dets, annotated = detector.detect_image(source, output=args.output, conf_threshold=args.conf)
        print(f"Detected {len(dets)} objects")


if __name__ == "__main__":
    main()
