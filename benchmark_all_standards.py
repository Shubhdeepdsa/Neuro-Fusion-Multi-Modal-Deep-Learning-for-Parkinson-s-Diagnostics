import torch
import time
import pandas as pd
from thop import profile
import torchvision.models as models


def benchmark_single_model(model_name, model, device, input_res=224):
    model = model.to(device)
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(1, 3, input_res, input_res).to(device)

    # 1. Computational Complexity (Params)
    params = sum(p.numel() for p in model.parameters())

    # 2. Computational Cost (FLOPs)
    try:
        macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
        flops = macs * 2
    except Exception as e:
        flops = 0  # Fallback for complex models

    # 3. Inference Time (Latency)
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            _ = model(dummy_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.time()
        for _ in range(100):
            _ = model(dummy_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()

    avg_ms = ((end_time - start_time) / 100) * 1000

    return {
        "Model Architecture": model_name,
        "Params (M)": round(params / 1e6, 2),
        "GFLOPs": round(flops / 1e9, 3),
        "Inference (ms)": round(avg_ms, 2),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"🖥️ Benchmarking on: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n"
    )

    # Define the models requested by your reviewers
    comparison_suite = [
        ("AlexNet (Classic)", models.alexnet(), 224),
        ("ResNet-50 (Standard)", models.resnet50(), 224),
        ("DenseNet-121", models.densenet121(), 224),
        ("Inception-v3", models.inception_v3(init_weights=False), 299),  # Needs 299x299
        ("ViT-B/16 (Transformer)", models.vit_b_16(), 224),
        ("MobileNet-V2 (Light)", models.mobilenet_v2(), 224),
    ]

    results = []
    for name, model, res in comparison_suite:
        print(f"📊 Analyzing {name}...")
        results.append(benchmark_single_model(name, model, device, res))

    # Add your actual FusionNet results from your previous run here
    results.append(
        {
            "Model Architecture": "Proposed FusionNet (Ours)",
            "Params (M)": 6.97,
            "GFLOPs": 0.93,
            "Inference (ms)": 10.37,
        }
    )

    # Generate Table
    df = pd.DataFrame(results)
    df.to_csv("comprehensive_comparison.csv", index=False)
    print("\n" + "=" * 60)
    print(df.to_string(index=False))
    print("=" * 60)
    print("\n✅ Results saved to 'comprehensive_comparison.csv'")
