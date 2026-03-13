import torch
import time
from thop import profile
from models.fusion_net import MultiModalPDFusionNet


def run_benchmark():
    print("==================================================")
    print("🔬 RUNNING AI BENCHMARKING & PROFILING...")
    print("==================================================")

    # 1. Setup Device and Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalPDFusionNet().to(device)
    model.eval()  # Must be in eval mode for accurate inference timing

    # 2. Create a "Dummy" Patient (Batch Size = 1)
    # This perfectly mimics the data shape of 1 Image and 1 Gait file
    dummy_img = torch.randn(1, 3, 224, 224).to(device)
    dummy_gait = torch.randn(1, 8, 12000).to(device)

    # --- METRIC 3: COMPUTATIONAL COMPLEXITY (Parameters) ---
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📦 Computational Complexity: {total_params / 1e6:.2f} Million Parameters")

    # --- METRIC 2: COMPUTATIONAL COST (FLOPs) ---
    # We use thop to count the exact number of mathematical operations
    print("🧮 Calculating FLOPs (Please wait...)")
    macs, params = profile(model, inputs=(dummy_img, dummy_gait), verbose=False)
    # 1 MAC (Multiply-Accumulate) is roughly equal to 2 FLOPs in standard hardware
    flops = macs * 2
    print(f"⚙️ Computational Cost: {flops / 1e9:.2f} GFLOPs (Giga-FLOPs)")

    # --- METRIC 4: INFERENCE TIME ---
    print("⏱️ Clocking Inference Time (Averaged over 100 runs)...")

    # GPU Warmup (First run is always slower due to memory allocation)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_img, dummy_gait)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.time()

    # Run exactly 100 times to get a reliable average
    iterations = 100
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_img, dummy_gait)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.time()

    avg_time_seconds = (end_time - start_time) / iterations
    avg_time_ms = avg_time_seconds * 1000

    print(f"⚡ Average Inference Time: {avg_time_ms:.2f} milliseconds per patient")
    print("==================================================")

    print("\n💡 Tip for your Paper:")
    print("Create a table comparing these results against standard architectures")
    print("(e.g., standard ResNet50 has ~25M parameters and ~8 GFLOPs).")
    print("This will prove your model is both lightweight and highly accurate!")


if __name__ == "__main__":
    run_benchmark()
