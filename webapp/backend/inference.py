from __future__ import annotations

import base64
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from .model import MaxScoreDigitNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LoadedCheckpoint:
    path: Path
    model: MaxScoreDigitNet
    weight: float
    mean: float
    std: float
    best_val_acc: float


@dataclass
class PreprocessedCandidate:
    name: str
    image_array: np.ndarray


class IdentityTransform:
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class FixedAffineTransform:
    def __init__(
        self,
        rotation_degrees: float = 0.0,
        tx_ratio: float = 0.0,
        ty_ratio: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        self.angle_radians = math.radians(rotation_degrees)
        self.tx_ratio = tx_ratio
        self.ty_ratio = ty_ratio
        self.scale = scale

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        theta = torch.tensor(
            [
                [self.scale * math.cos(self.angle_radians), -self.scale * math.sin(self.angle_radians), self.tx_ratio],
                [self.scale * math.sin(self.angle_radians), self.scale * math.cos(self.angle_radians), self.ty_ratio],
            ],
            dtype=tensor.dtype,
            device=tensor.device,
        ).unsqueeze(0)
        batch = tensor.unsqueeze(0)
        grid = F.affine_grid(theta, batch.size(), align_corners=False)
        warped = F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped.squeeze(0)


class DigitInferencer:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_tta = os.getenv("ENABLE_TTA", "true").lower() == "true"
        self.enable_polarity_ensemble = os.getenv("ENABLE_POLARITY_ENSEMBLE", "true").lower() == "true"
        self.enable_stroke_ensemble = os.getenv("ENABLE_STROKE_ENSEMBLE", "true").lower() == "true"
        self.weight_power = float(os.getenv("ENSEMBLE_WEIGHT_POWER", "4.0"))
        self.prediction_temperature = float(os.getenv("PREDICTION_TEMPERATURE", "1.0"))
        self.checkpoints = self._load_checkpoints()

    @property
    def is_ready(self) -> bool:
        return bool(self.checkpoints)

    def status(self) -> dict:
        return {
            "ready": self.is_ready,
            "device": str(self.device),
            "enable_tta": self.enable_tta,
            "enable_polarity_ensemble": self.enable_polarity_ensemble,
            "enable_stroke_ensemble": self.enable_stroke_ensemble,
            "checkpoints": [
                {
                    "path": str(item.path),
                    "weight": item.weight,
                    "best_val_acc": item.best_val_acc,
                }
                for item in self.checkpoints
            ],
        }

    def _checkpoint_paths(self) -> list[Path]:
        explicit = os.getenv("CHECKPOINT_PATHS", "").strip()
        if explicit:
            paths = [Path(part.strip()) for part in explicit.split(",") if part.strip()]
            return [path for path in paths if path.exists()]

        checkpoint_dir = Path(os.getenv("CHECKPOINT_DIR", str(PROJECT_ROOT / "outputs_t4_maxscore")))
        if checkpoint_dir.exists():
            return sorted(checkpoint_dir.glob("maxscore_seed*_fold*.pt"))
        return []

    def _load_checkpoints(self) -> list[LoadedCheckpoint]:
        loaded: list[LoadedCheckpoint] = []
        for checkpoint_path in self._checkpoint_paths():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model = MaxScoreDigitNet(num_classes=10).to(self.device)
            model.load_state_dict(checkpoint["ema_state_dict"])
            model.eval()

            best_val_acc = float(checkpoint.get("best_val_acc", 1.0))
            weight = max(best_val_acc, 1e-6) ** self.weight_power
            loaded.append(
                LoadedCheckpoint(
                    path=checkpoint_path,
                    model=model,
                    weight=weight,
                    mean=float(checkpoint["normalization_mean"]),
                    std=max(float(checkpoint["normalization_std"]), 1e-6),
                    best_val_acc=best_val_acc,
                )
            )
        return loaded

    def predict_from_data_url(self, data_url: str, source: str = "unknown") -> dict:
        if not self.is_ready:
            raise RuntimeError("No checkpoints found. Put trained .pt files into outputs_t4_maxscore or set CHECKPOINT_PATHS.")

        image = self._decode_data_url(data_url)
        candidates = self._build_preprocess_candidates(image, source=source)
        evaluated = self._evaluate_candidates(candidates)
        combined = self._combine_candidate_predictions(evaluated)
        return self._prediction_payload(combined)

    def debug_from_data_url(self, data_url: str, source: str = "unknown") -> dict:
        if not self.is_ready:
            raise RuntimeError("No checkpoints found. Put trained .pt files into outputs_t4_maxscore or set CHECKPOINT_PATHS.")

        image = self._decode_data_url(data_url)
        candidates = self._build_preprocess_candidates(image, source=source)
        evaluated = self._evaluate_candidates(candidates)
        best = evaluated[0]
        combined = self._combine_candidate_predictions(evaluated)

        return {
            "selected_candidate": best["name"],
            "prediction": self._prediction_payload(combined),
            "candidates": [
                {
                    "name": item["name"],
                    "score": item["score"],
                    "selected": item["name"] == best["name"],
                    "preview": self._array_to_data_url(item["image_array"]),
                    "prediction": int(item["probabilities"].argmax()),
                    "confidence": float(item["probabilities"].max()),
                    "top3": self._topk_probabilities(item["probabilities"], k=3),
                }
                for item in evaluated
            ],
        }

    def _prediction_payload(self, probabilities: np.ndarray) -> dict:
        top_index = int(probabilities.argmax())
        ranked = sorted(
            [{"digit": idx, "probability": float(probabilities[idx])} for idx in range(10)],
            key=lambda item: item["probability"],
            reverse=True,
        )
        return {
            "prediction": top_index,
            "confidence": float(probabilities[top_index]),
            "probabilities": ranked,
        }

    def _topk_probabilities(self, probabilities: np.ndarray, k: int = 3) -> list[dict]:
        ranked = sorted(
            [{"digit": idx, "probability": float(probabilities[idx])} for idx in range(10)],
            key=lambda item: item["probability"],
            reverse=True,
        )
        return ranked[:k]

    def _decode_data_url(self, data_url: str) -> Image.Image:
        if "," not in data_url:
            raise ValueError("Invalid image payload.")
        _, encoded = data_url.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            white_background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(white_background, rgba).convert("L")
        else:
            image = image.convert("L")
        return image

    def _build_preprocess_candidates(self, image: Image.Image, source: str = "unknown") -> list[PreprocessedCandidate]:
        base = ImageOps.autocontrast(image)
        base_array = np.asarray(base, dtype=np.float32) / 255.0

        candidates: list[PreprocessedCandidate] = []
        for polarity_name, polarity_array in self._polarity_candidates(base_array):
            normalized = self._normalize_intensity(polarity_array, source=source)
            processed = self._preprocess_array(normalized, source=source)
            candidates.append(PreprocessedCandidate(name=polarity_name, image_array=processed))

            if self.enable_stroke_ensemble:
                candidates.append(PreprocessedCandidate(name=f"{polarity_name}_bold", image_array=self._stroke_bold(processed)))
                candidates.append(PreprocessedCandidate(name=f"{polarity_name}_light", image_array=self._stroke_light(processed)))

        deduped: list[PreprocessedCandidate] = []
        seen = set()
        for candidate in candidates:
            key = candidate.image_array.tobytes()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)

        if not deduped:
            raise ValueError("Unable to build a valid digit candidate from the input image.")
        return deduped

    def _polarity_candidates(self, array: np.ndarray) -> list[tuple[str, np.ndarray]]:
        original = array.copy()
        inverted = 1.0 - array

        original_score = self._foreground_score(original)
        inverted_score = self._foreground_score(inverted)
        primary = ("inverted", inverted) if inverted_score >= original_score else ("original", original)
        secondary = ("original", original) if primary[0] == "inverted" else ("inverted", inverted)

        if self.enable_polarity_ensemble:
            return [primary, secondary]
        return [primary]

    def _foreground_score(self, array: np.ndarray) -> float:
        centered = array[2:-2, 2:-2]
        return float(centered.mean() + centered.max() * 0.35 - array.mean() * 0.15)

    def _normalize_intensity(self, array: np.ndarray, source: str = "unknown") -> np.ndarray:
        array = np.clip(array, 0.0, 1.0)
        q_low = float(np.quantile(array, 0.02))
        q_high = float(np.quantile(array, 0.98))
        if q_high - q_low > 1e-6:
            array = np.clip((array - q_low) / (q_high - q_low), 0.0, 1.0)
        gamma = 0.78 if source == "draw" else 0.9
        array = np.power(array, gamma, dtype=np.float32)
        return array.astype(np.float32)

    def _preprocess_array(self, array: np.ndarray, source: str = "unknown") -> np.ndarray:
        threshold = self._adaptive_threshold(array, source=source)
        mask = array > threshold
        if not mask.any():
            raise ValueError("Canvas is empty. Please draw a digit first.")

        mask = self._largest_connected_component(mask)
        rows, cols = np.where(mask)
        top, bottom = rows.min(), rows.max()
        left, right = cols.min(), cols.max()
        pad_y = max(2, int(round((bottom - top + 1) * 0.12)))
        pad_x = max(2, int(round((right - left + 1) * 0.12)))
        top = max(0, top - pad_y)
        bottom = min(array.shape[0] - 1, bottom + pad_y)
        left = max(0, left - pad_x)
        right = min(array.shape[1] - 1, right + pad_x)
        cropped = array[top : bottom + 1, left : right + 1]

        height, width = cropped.shape
        side = max(height, width)
        square = np.zeros((side, side), dtype=np.float32)
        row_offset = (side - height) // 2
        col_offset = (side - width) // 2
        square[row_offset : row_offset + height, col_offset : col_offset + width] = cropped

        resized = Image.fromarray((square * 255).astype(np.uint8), mode="L").resize((20, 20), Image.Resampling.LANCZOS)
        resized_array = np.asarray(resized, dtype=np.float32) / 255.0
        resized_array = np.clip(resized_array, 0.0, 1.0)

        canvas = np.zeros((28, 28), dtype=np.float32)
        canvas[4:24, 4:24] = resized_array
        centered = self._center_by_mass(canvas)
        centered = self._deskew(centered)
        centered = self._center_by_mass(centered)
        centered = np.clip(centered, 0.0, 1.0)
        return centered.reshape(1, 28, 28)

    def _adaptive_threshold(self, array: np.ndarray, source: str = "unknown") -> float:
        high = float(np.quantile(array, 0.90))
        mean = float(array.mean())
        if source == "draw":
            return max(0.12, min(0.42, 0.58 * high + 0.16 * mean))
        return max(0.08, min(0.35, 0.45 * high + 0.25 * mean))

    def _largest_connected_component(self, mask: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        best_component: list[tuple[int, int]] = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for y in range(height):
            for x in range(width):
                if not mask[y, x] or visited[y, x]:
                    continue

                stack = [(y, x)]
                visited[y, x] = True
                component: list[tuple[int, int]] = []

                while stack:
                    cy, cx = stack.pop()
                    component.append((cy, cx))
                    for dy, dx in directions:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))

                if len(component) > len(best_component):
                    best_component = component

        if not best_component:
            return mask

        largest = np.zeros_like(mask, dtype=bool)
        ys, xs = zip(*best_component)
        largest[np.array(ys), np.array(xs)] = True
        return largest

    def _center_by_mass(self, array: np.ndarray) -> np.ndarray:
        total = array.sum()
        if total <= 0:
            return array

        yy, xx = np.indices(array.shape)
        center_y = float((yy * array).sum() / total)
        center_x = float((xx * array).sum() / total)
        shift_y = int(round(13.5 - center_y))
        shift_x = int(round(13.5 - center_x))
        return self._shift(array, shift_y, shift_x)

    def _shift(self, array: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
        shifted = np.zeros_like(array)

        src_y_start = max(0, -shift_y)
        src_y_end = min(array.shape[0], array.shape[0] - shift_y) if shift_y >= 0 else array.shape[0]
        dst_y_start = max(0, shift_y)
        dst_y_end = dst_y_start + (src_y_end - src_y_start)

        src_x_start = max(0, -shift_x)
        src_x_end = min(array.shape[1], array.shape[1] - shift_x) if shift_x >= 0 else array.shape[1]
        dst_x_start = max(0, shift_x)
        dst_x_end = dst_x_start + (src_x_end - src_x_start)

        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = array[src_y_start:src_y_end, src_x_start:src_x_end]
        return shifted

    def _deskew(self, array: np.ndarray) -> np.ndarray:
        mask = array > max(0.10, float(array.mean()) * 0.6)
        if not mask.any():
            return array

        yy, xx = np.indices(array.shape, dtype=np.float32)
        mass = array.sum()
        if mass <= 1e-6:
            return array

        cx = float((xx * array).sum() / mass)
        cy = float((yy * array).sum() / mass)
        x_shifted = xx - cx
        y_shifted = yy - cy
        mu11 = float((x_shifted * y_shifted * array).sum())
        mu02 = float(((y_shifted ** 2) * array).sum())

        if abs(mu02) < 1e-6:
            return array

        skew = mu11 / mu02
        skew = float(np.clip(skew, -0.35, 0.35))
        if abs(skew) < 1e-3:
            return array

        tensor = torch.from_numpy(array).float().unsqueeze(0).unsqueeze(0)
        theta = torch.tensor(
            [[[1.0, skew, -0.5 * skew], [0.0, 1.0, 0.0]]],
            dtype=tensor.dtype,
        )
        grid = F.affine_grid(theta, tensor.size(), align_corners=False)
        deskewed = F.grid_sample(tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return np.clip(deskewed.squeeze(0).squeeze(0).numpy(), 0.0, 1.0)

    def _stroke_bold(self, image_array: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(image_array).float().unsqueeze(0)
        dilated = F.max_pool2d(tensor, kernel_size=3, stride=1, padding=1)
        return np.clip(dilated.squeeze(0).numpy(), 0.0, 1.0)

    def _stroke_light(self, image_array: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(image_array).float().unsqueeze(0)
        eroded = -F.max_pool2d(-tensor, kernel_size=3, stride=1, padding=1)
        return np.clip(eroded.squeeze(0).numpy(), 0.0, 1.0)

    def _tta_transforms(self) -> list:
        if not self.enable_tta:
            return [IdentityTransform()]

        return [
            IdentityTransform(),
            FixedAffineTransform(tx_ratio=0.05),
            FixedAffineTransform(tx_ratio=-0.05),
            FixedAffineTransform(ty_ratio=0.05),
            FixedAffineTransform(ty_ratio=-0.05),
            FixedAffineTransform(rotation_degrees=4.0),
            FixedAffineTransform(rotation_degrees=-4.0),
            FixedAffineTransform(scale=0.96),
            FixedAffineTransform(scale=1.04),
        ]

    @torch.no_grad()
    def _ensemble_predict(self, image_array: np.ndarray) -> np.ndarray:
        tta_transforms = self._tta_transforms()
        probability_sum = np.zeros(10, dtype=np.float32)
        weight_sum = 0.0

        for checkpoint in self.checkpoints:
            base_tensor = torch.from_numpy(image_array).float().unsqueeze(0).to(self.device)
            checkpoint_probs = torch.zeros((1, 10), dtype=torch.float32, device=self.device)

            for transform in tta_transforms:
                transformed = transform(base_tensor[0]).unsqueeze(0)
                normalized = (transformed - checkpoint.mean) / checkpoint.std
                logits = checkpoint.model(normalized)
                if abs(self.prediction_temperature - 1.0) > 1e-6:
                    logits = logits / self.prediction_temperature
                checkpoint_probs += torch.softmax(logits, dim=1)

            checkpoint_probs /= len(tta_transforms)
            probability_sum += checkpoint_probs.squeeze(0).cpu().numpy() * checkpoint.weight
            weight_sum += checkpoint.weight

        probability_sum /= max(weight_sum, 1e-6)
        return probability_sum

    def _evaluate_candidates(self, candidates: list[PreprocessedCandidate]) -> list[dict]:
        evaluated: list[dict] = []
        for candidate in candidates:
            probabilities = self._ensemble_predict(candidate.image_array)
            score = self._candidate_score(probabilities)
            evaluated.append(
                {
                    "name": candidate.name,
                    "image_array": candidate.image_array,
                    "probabilities": probabilities,
                    "score": score,
                }
            )
        evaluated.sort(key=lambda item: item["score"], reverse=True)
        return evaluated

    def _candidate_score(self, probabilities: np.ndarray) -> float:
        sorted_probs = np.sort(probabilities)[::-1]
        top1 = float(sorted_probs[0])
        top2 = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        top3 = float(sorted_probs[2]) if len(sorted_probs) > 2 else 0.0
        return top1 + (top1 - top2) * 0.35 + (top2 - top3) * 0.1

    def _combine_candidate_predictions(self, evaluated: list[dict]) -> np.ndarray:
        if not evaluated:
            raise ValueError("No evaluated candidates were available.")

        top_candidates = evaluated[: min(4, len(evaluated))]
        scores = np.array([item["score"] for item in top_candidates], dtype=np.float32)
        scores = scores - scores.max()
        weights = np.exp(scores * 4.0)
        weights = weights / max(weights.sum(), 1e-6)

        combined = np.zeros(10, dtype=np.float32)
        for weight, item in zip(weights, top_candidates):
            combined += item["probabilities"] * float(weight)

        return combined / max(combined.sum(), 1e-6)

    def _array_to_data_url(self, image_array: np.ndarray) -> str:
        array_2d = image_array.squeeze(0)
        image = Image.fromarray((array_2d * 255).astype(np.uint8), mode="L")
        image = image.resize((140, 140), Image.Resampling.NEAREST)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
