"""
Quick manual test client for the Image Prediction API.

Usage:
    python test_client.py path/to/image.jpg
"""

import sys
import requests

API_URL = "http://localhost:8000/predict"


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_client.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    with open(image_path, "rb") as f:
        files = {"file": (image_path, f, "image/jpeg")}
        response = requests.post(API_URL, files=files, params={"top_k": 5})

    if response.status_code == 200:
        data = response.json()
        print(f"\nModel: {data['model']}  |  Inference time: {data['inference_time_ms']} ms\n")
        for i, pred in enumerate(data["predictions"], start=1):
            print(f"  {i}. {pred['label']:<30} {pred['confidence']:.2%}")
    else:
        print(f"Error {response.status_code}: {response.text}")


if __name__ == "__main__":
    main()
