# Music Covers Generator

Batch generate 1000 unique album cover images for music tracks using OpenAI's `gpt-image-1` API.

## Features

- Reads track metadata from `tracks_1000.json` (mood, category, instruments, energy level, etc.)
- Generates a unique visual prompt per track — varying art style, color palette, and composition
- Outputs 360×360 JPEG images at ~10KB each
- 5 concurrent workers with configurable rate limiting
- Resume support: re-run to skip completed images and retry failures
- Full logging to console and file

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Set your OpenAI API key as an environment variable, then run:

```powershell
# PowerShell
$env:OPENAI_API_KEY = "sk-..."
python generate_covers.py
```

```bash
# Linux / macOS
export OPENAI_API_KEY="sk-..."
python generate_covers.py
```

Generated images are saved to `./covers/`.

## Configuration

Edit the top of `generate_covers.py` to adjust:

| Parameter | Default | Description |
|---|---|---|
| `QUALITY` | `low` | Image quality: low ($0.011), medium ($0.042), high ($0.167) per image |
| `REQUESTS_PER_MINUTE` | `4` | Rate limit — increase based on your OpenAI tier |
| `MAX_WORKERS` | `5` | Concurrent API requests |
| `TARGET_KB` | `10` | Target JPEG file size in KB |
| `IMAGE_SIZE` | `(360, 360)` | Output image dimensions |

## Cost Estimate

| Quality | Per Image | 1000 Images |
|---|---|---|
| low | $0.011 | ~$11 |
| medium | $0.042 | ~$42 |
| high | $0.167 | ~$167 |
