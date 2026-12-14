from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import json
import runpy
import subprocess
import sys
from urllib.request import urlretrieve


UPSTREAM_URL = "https://github.com/Megvii-BaseDetection/YOLOX.git"
UPSTREAM_COMMIT = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
MODEL_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
    "0.1.1rc0/yolox_nano.onnx"
)
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
CACHE = Path(__file__).resolve().parent / ".cache"


def prepare_upstream(cache):
    upstream = cache / "YOLOX"
    if not (upstream / ".git").is_dir():
        subprocess.run(["git", "init", str(upstream)], check=True)
    current = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if current.stdout.strip() != UPSTREAM_COMMIT:
        subprocess.run(
            ["git", "-C", str(upstream), "fetch", "--depth", "1",
             UPSTREAM_URL, UPSTREAM_COMMIT],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(upstream), "checkout", "--detach", UPSTREAM_COMMIT],
            check=True,
        )
    return upstream


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare_model(cache):
    model = cache / "yolox_nano.onnx"
    if model.is_file() and sha256(model) == MODEL_SHA256:
        return model
    download = model.with_suffix(".part")
    try:
        urlretrieve(MODEL_URL, download)
        if sha256(download) != MODEL_SHA256:
            raise ValueError("The downloaded model failed SHA-256 verification.")
        download.replace(model)
    finally:
        download.unlink(missing_ok=True)
    return model


def main():
    parser = ArgumentParser(description="Run the official YOLOX-Nano image demo.")
    parser.add_argument("--score", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=Path("demo_output"))
    parser.add_argument("--image", type=Path, help="Defaults to upstream assets/dog.jpg.")
    args = parser.parse_args()
    if not 0 <= args.score <= 1:
        parser.error("--score must be between 0 and 1.")

    CACHE.mkdir(parents=True, exist_ok=True)
    upstream = prepare_upstream(CACHE)
    model = prepare_model(CACHE)
    image = args.image if args.image else upstream / "assets" / "dog.jpg"
    if not image.is_file():
        parser.error(f"Image file does not exist: {image}")

    script = upstream / "demo" / "ONNXRuntime" / "onnx_inference.py"
    sys.path.insert(0, str(upstream))
    sys.argv = [
        str(script), "-m", str(model), "-i", str(image), "-o", str(args.output),
        "-s", str(args.score), "--input_shape", "416,416",
    ]
    demo = runpy.run_path(str(script), run_name="__main__")

    image_output = args.output / image.name
    if not image_output.is_file() or image_output.stat().st_size == 0:
        raise RuntimeError(f"The demo did not save an image to {image_output}.")

    classes = demo["COCO_CLASSES"]
    candidates = demo["dets"] if demo["dets"] is not None else ()
    detections = [
        {"class": classes[int(row[5])], "score": float(row[4]),
         "xyxy": [float(value) for value in row[:4]]}
        for row in candidates if row[4] >= args.score
    ]
    report = {
        "image": image.name,
        "upstream_commit": UPSTREAM_COMMIT,
        "input_shape": demo["session"].get_inputs()[0].shape,
        "output_shape": list(demo["output"][0].shape),
        "execution_providers": demo["session"].get_providers(),
        "score_threshold": args.score,
        "detections": detections,
    }
    report_path = args.output / "detections.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Image: {image_output}\nDetections: {report_path}")


if __name__ == "__main__":
    main()
