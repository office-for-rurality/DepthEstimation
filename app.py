import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def get_plateform() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    device = get_plateform()

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # True = Depth, False = Camera
    show_depth = True

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            flipped = cv2.flip(frame, 1)
            h, w = flipped.shape[:2]

            if show_depth:
                rgb_frame = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                inputs = processor(images=pil_image, return_tensors="pt").to(device)

                with torch.inference_mode():
                    outputs = model(**inputs)
                    predicted_depth = outputs.predicted_depth

                depth_resized = torch.nn.functional.interpolate(
                    predicted_depth.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

                depth_np = depth_resized.detach().cpu().numpy()
                d_min, d_max = depth_np.min(), depth_np.max()
                if d_max - d_min > 1e-6:
                    depth_norm = (depth_np - d_min) / (d_max - d_min)
                else:
                    depth_norm = np.zeros_like(depth_np)

                depth_u8 = (depth_norm * 255).astype(np.uint8)
                display_frame = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
            else:
                display_frame = flipped

            cv2.imshow("Depth estimation | Press TAB to switch - Q to quit", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 9:  # Press Tab
                show_depth = not show_depth
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()