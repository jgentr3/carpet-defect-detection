"""Export backbone weights to a portable file for offline use.

Run this once on a machine with internet access, then copy the output file
to air-gapped machines and set backbone.weights_path in config.yaml.

Usage:
    python experiments/export_backbone_weights.py
    python experiments/export_backbone_weights.py --output weights/wide_resnet50_2.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import timm
import torch


def main():
    parser = argparse.ArgumentParser(description="Export backbone weights for offline use")
    parser.add_argument(
        "--backbone", default="wide_resnet50_2",
        help="timm model name (default: wide_resnet50_2)",
    )
    parser.add_argument(
        "--output", default="weights/wide_resnet50_2.pth",
        help="Output file path (default: weights/wide_resnet50_2.pth)",
    )
    args = parser.parse_args()

    print(f"Downloading {args.backbone} pretrained weights...")
    model = timm.create_model(args.backbone, pretrained=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(model.state_dict(), args.output)
    size_mb = os.path.getsize(args.output) / 1e6
    print(f"Saved to {args.output} ({size_mb:.1f} MB)")
    print()
    print("To use on another machine, set in config.yaml:")
    print(f"  backbone:")
    print(f"    weights_path: \"{args.output}\"")


if __name__ == "__main__":
    main()
