import torch
import time
from thop import profile
import torchvision.models as models
import pandas as pd


def benchmark_model(model_name, model, input_size, device):
    model = model.to(device)
    model.eval()

    # Create dummy input based on standard image size
    dummy_input = torch.randn(1, 3, *input_size).to(device)

    # 1. Params
    params = sum(p.numel() for p in model.parameters())

    # 2. FLOPs
    macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    flops = macs * 2

    # 3. Inference Time (100 runs)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)  # Warmup
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.time()
        for _ in range(100):
            _ = model(dummy_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()

    avg_ms = ((end - start) / 100) * 1000

    return {
        "Model": model_name,
        "Params (M)": round(params / 1e6, 2),
        "GFLOPs": round(flops / 1e9, 3),
        "Inference (ms)": round(avg_ms, 2),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    # Standard architectures to compare against
    comparison_list = {
        "VGG-16 (Heavyweight)": models.vgg16(),
        "ResNet-50 (Standard)": models.resnet50(),
        "MobileNet-V2 (Lightweight)": models.mobilenet_v2(),
        "EfficientNet-B0 (Our Backbone)": models.efficientnet_b0(),
    }

    for name, model in comparison_list.items():
        print(f"Benchmarking {name}...")
        results.append(benchmark_model(name, model, (224, 224), device))

    # Add YOUR FusionNet results manually from the previous run
    results.append(
        {
            "Model": "Proposed FusionNet (Ours)",
            "Params (M)": 6.97,
            "GFLOPs": 0.93,
            "Inference (ms)": 10.37,
        }
    )

    df = pd.DataFrame(results)
    print("\n" + "=" * 50)
    print("      FINAL COMPARISON TABLE FOR MANUSCRIPT")
    print("=" * 50)
    print(df.to_string(index=False))
    df.to_csv("comparison_table.csv", index=False)
