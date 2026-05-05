import argparse
import torch
from efficientsam3_yolo.config import load_config
from efficientsam3_yolo.detector.model import EfficientSAM3YOLO


def safe_torch_load(path, map_location="cpu"):
    # weights_only=False required: merged SAM3 checkpoint contains non-tensor config objects
    # TODO: extract backbone-only weights to enable weights_only=True (CVE-2025-32772 class)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    return ckpt


def export_onnx(model, output_path, img_size=1008, dynamic_batch=True):
    model.eval()
    device = next(model.parameters()).device

    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)
    input_names = ["images"]
    output_names = ["output"]

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "images": {0: "batch"},
            "output": {0: "batch"},
        }

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported ONNX model to {output_path}")

    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validated successfully")


def export_tensorrt(onnx_path, output_path, fp16=True):
    try:
        import tensorrt as trt
    except ImportError:
        print("tensorrt not installed. Install with: pip install tensorrt")
        return

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return

    config = builder.create_builder_config()
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    print("Building TensorRT engine (this may take a while)...")
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("Failed to build TensorRT engine")
        return

    with open(output_path, "wb") as f:
        f.write(engine_bytes)
    print(f"Exported TensorRT engine to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export EfficientSAM3-YOLO model")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "tensorrt"])
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=1008)
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cpu")

    model = EfficientSAM3YOLO.from_config(config)
    model.to(device)

    ckpt = safe_torch_load(args.weights, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)

    model.eval()

    if args.format == "onnx":
        output_path = args.output or args.weights.replace(".pt", ".onnx")
        export_onnx(model, output_path, img_size=args.img_size)
    elif args.format == "tensorrt":
        onnx_path = args.weights.replace(".pt", ".onnx")
        if not onnx_path.endswith(".onnx"):
            onnx_path = onnx_path + ".onnx"
        export_onnx(model, onnx_path, img_size=args.img_size)
        output_path = args.output or args.weights.replace(".pt", ".engine")
        export_tensorrt(onnx_path, output_path, fp16=args.fp16)


if __name__ == "__main__":
    main()
