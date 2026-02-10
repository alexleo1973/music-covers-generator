"""
Generate 1000 song cover images using OpenAI gpt-image-1 API.

Usage:
    1. Set environment variable:  $env:OPENAI_API_KEY = "sk-..."
    2. Install dependencies:      pip install -r requirements.txt
    3. Run:                        python generate_covers.py

Features:
    - Reads tracks_1000.json and generates one cover per track
    - Translates music metadata (mood, category, energy) into visual prompts
    - Resizes to 360x360, compresses to ~10KB JPEG
    - 5 concurrent workers with rate limiting
    - Resume support: skips already-generated images on re-run
    - Full logging to console and generate_covers.log
"""

import json
import os
import re
import io
import time
import base64
import hashlib
import logging
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from PIL import Image


# ═══════════════════════════════════════════════════════════════════
#  Configuration — adjust these as needed
# ═══════════════════════════════════════════════════════════════════

API_KEY = os.environ.get("OPENAI_API_KEY", "")
INPUT_JSON = Path(__file__).parent / "tracks_1000.json"
OUTPUT_DIR = Path(__file__).parent / "covers"

IMAGE_SIZE = (360, 360)          # Final output dimensions
TARGET_KB = 10                   # Target JPEG file size in KB
MAX_WORKERS = 5                  # Concurrent API requests
MAX_RETRIES = 3                  # Retries per failed request
MODEL = "gpt-image-1"           # OpenAI image model
QUALITY = "low"                  # low=$0.011  medium=$0.042  high=$0.167
GENERATE_SIZE = "1024x1024"     # API generation size (resized later)

# Rate limiting — set based on your OpenAI tier:
#   Tier 1-3: 7 RPM  |  Tier 4: 15 RPM  |  Tier 5: 50 RPM
REQUESTS_PER_MINUTE = 4


# ═══════════════════════════════════════════════════════════════════
#  Logging
# ═══════════════════════════════════════════════════════════════════

LOG_FILE = Path(__file__).parent / "generate_covers.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger("cover_gen")


# ═══════════════════════════════════════════════════════════════════
#  Rate Limiter
# ═══════════════════════════════════════════════════════════════════

class RateLimiter:
    """Thread-safe rate limiter that enforces max N requests per minute."""

    def __init__(self, max_per_minute: int):
        self.min_interval = 60.0 / max_per_minute
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self):
        with self._lock:
            now = time.time()
            wait_time = self.min_interval - (now - self._last)
            if wait_time > 0:
                time.sleep(wait_time)
            self._last = time.time()


# ═══════════════════════════════════════════════════════════════════
#  Diversity Engine — ensures every cover looks unique
# ═══════════════════════════════════════════════════════════════════

def _track_hash(track_id: str) -> int:
    """Deterministic hash from track_id for reproducible random selection."""
    return int(hashlib.md5(track_id.encode()).hexdigest(), 16)


# 20 distinct art styles — each track picks one based on its hash
ART_STYLES = [
    "flat vector minimalist illustration, clean lines, solid color blocks",
    "watercolor painting, soft wet edges, pigment bleeding, textured paper",
    "3D rendered abstract sculpture, glossy surfaces, studio lighting",
    "paper cut-out layered collage, depth and shadows between layers",
    "geometric low-poly art, triangular facets, crystalline structure",
    "oil painting with thick impasto brushstrokes, rich texture",
    "Japanese ukiyo-e woodblock print style, bold outlines, flat color",
    "retro risograph print, halftone dots, slight misregistration, grain",
    "cyberpunk digital glitch art, data moshing, scan lines, pixel sorting",
    "Art Deco poster style, gold accents, symmetrical ornamental patterns",
    "ink wash sumi-e painting, monochrome gradients, zen brushwork",
    "neon sign on dark wall, glowing tubes, reflections on wet surface",
    "stained glass mosaic, lead lines, jewel-tone translucent colors",
    "double exposure photography, two overlapping scenes merging",
    "pencil sketch with selective color highlights, hand-drawn feel",
    "abstract marble fluid art, swirling paint pours, organic patterns",
    "vintage travel poster, bold typography-free illustration, retro palette",
    "isometric 3D pixel art, voxel style, tiny detailed scene",
    "botanical scientific illustration, detailed natural forms, clean background",
    "cosmic space nebula, stars, galaxies, astronomical photography style",
]

# 20 distinct color palettes
COLOR_PALETTES = [
    "warm sunset palette: coral, amber, burnt orange, golden yellow",
    "ocean depths palette: deep navy, teal, aquamarine, seafoam white",
    "forest palette: emerald green, moss, dark brown, dappled gold",
    "midnight palette: black, deep purple, electric blue, silver stars",
    "pastel dream palette: baby pink, lavender, mint, cream",
    "monochrome palette: black, white, and grays only",
    "autumn palette: burgundy, rust, mustard, olive green",
    "tropical palette: hot pink, lime green, turquoise, mango yellow",
    "earth tone palette: terracotta, sand, sage, chocolate brown",
    "ice palette: arctic white, pale blue, frost silver, crystal cyan",
    "fire palette: crimson red, flame orange, black, bright yellow",
    "vintage palette: faded teal, dusty rose, cream, sepia brown",
    "neon palette: electric pink, cyan, lime green on black",
    "royal palette: deep purple, gold, ivory, dark emerald",
    "desert palette: sand beige, terracotta red, sky blue, cactus green",
    "candy palette: bubblegum pink, sky blue, lemon yellow, mint green",
    "noir palette: charcoal, dark red, smoky grey, off-white",
    "spring palette: cherry blossom pink, fresh green, sky blue, white",
    "copper palette: bronze, copper, teal patina, dark wood",
    "aurora palette: green, violet, teal, magenta on dark sky",
]

# 15 composition / layout styles
COMPOSITIONS = [
    "centered single focal object, clean negative space around it",
    "radial symmetry emanating from center, mandala-like",
    "diagonal dynamic split, two contrasting halves",
    "scattered organic elements floating in space",
    "concentric circles rippling outward",
    "landscape horizon scene, layers of depth front to back",
    "extreme close-up macro detail of a single texture",
    "bird's-eye view looking straight down",
    "silhouette against a vivid gradient background",
    "repeating tessellated pattern filling the frame",
    "single large shape dominating with fine detail inside",
    "layered transparent overlapping forms",
    "vignette with bright center fading to dark edges",
    "asymmetric rule-of-thirds placement, off-center focus",
    "frame-within-frame, nested borders",
]

# Visual hints for instruments to make each track more unique
INSTRUMENT_VISUALS = {
    "piano":          "piano keys motif",
    "guitar":         "guitar silhouette",
    "electric guitar": "electric guitar with lightning",
    "ukulele":        "small ukulele shape, tropical feel",
    "violin":         "violin curves and strings",
    "cello":          "cello form, deep resonance",
    "strings":        "flowing string wave patterns",
    "brass":          "brass horn curves, golden shimmer",
    "trumpet":        "trumpet bell shape",
    "saxophone":      "saxophone silhouette, smoky",
    "flute":          "flute shape, airy lightness",
    "drums":          "drum circle shapes, percussive energy",
    "synth":          "synthesizer waveform patterns",
    "organ":          "pipe organ vertical lines",
    "harp":           "harp strings, ethereal arcs",
    "bass":           "deep bass waves, heavy vibrations",
    "claps":          "rhythmic circular ripples",
    "shaker":         "tiny scattered particles",
    "bells":          "bell shapes, crystalline sparkle",
    "marimba":        "wooden bar patterns, warm tone",
    "tabla":          "circular tabla shapes, earthy rhythm",
    "sitar":          "sitar curves, intricate patterns",
    "erhu":           "flowing silk ribbon shapes",
    "didgeridoo":     "deep circular drone patterns",
    "banjo":          "circular banjo head, folk energy",
    "accordion":      "accordion bellows pattern, zigzag",
    "harmonica":      "small harmonica grid, blues feel",
    "mandolin":       "mandolin teardrop shape",
}


# ═══════════════════════════════════════════════════════════════════
#  Prompt Builder — high diversity version
# ═══════════════════════════════════════════════════════════════════

def build_image_prompt(track: dict) -> str:
    """Translate track metadata into a unique visual prompt.

    Uses the track title as primary visual anchor, and deterministically
    picks an art style, color palette, and composition based on track_id
    hash so every cover looks distinct even within the same category.
    """
    track_id = track.get("track_id", "")
    title = track.get("title", "Untitled")
    category = track.get("category", "").strip()
    mood = track.get("mood", "").strip()
    instruments = track.get("instruments", "").strip()
    use_case = track.get("use_case", "").strip()
    energy = track.get("energy_level", 3)

    h = _track_hash(track_id)

    # --- Pick unique style, palette, composition from hash ---
    art_style = ART_STYLES[h % len(ART_STYLES)]
    color_palette = COLOR_PALETTES[(h >> 4) % len(COLOR_PALETTES)]
    composition = COMPOSITIONS[(h >> 8) % len(COMPOSITIONS)]

    # --- Title as primary visual concept ---
    # The title (e.g. "Modern Fire", "Wild Forest", "Midnight Moon")
    # becomes the main subject of the image
    title_visual = f'Visual concept inspired by the phrase "{title}"'

    # --- Instrument accent (pick up to 2 for subtle visual hints) ---
    inst_list = [i.strip().lower() for i in instruments.split(",")]
    inst_hints = []
    for inst in inst_list[:2]:
        for key, val in INSTRUMENT_VISUALS.items():
            if key in inst:
                inst_hints.append(val)
                break
    inst_desc = f", subtle motifs: {', '.join(inst_hints)}" if inst_hints else ""

    # --- Energy affects intensity ---
    if energy >= 5:
        energy_desc = "extremely vibrant and intense"
    elif energy >= 4:
        energy_desc = "bold and dynamic"
    elif energy >= 3:
        energy_desc = "balanced and clear"
    elif energy >= 2:
        energy_desc = "soft and gentle"
    else:
        energy_desc = "minimal and whisper-quiet"

    # --- Mood as atmosphere modifier ---
    mood_desc = mood.lower() if mood else "balanced"

    # --- Use case as scene hint ---
    use_hint = f', evoking a sense of "{use_case.lower()}"' if use_case else ""

    prompt = (
        f"Square album cover art. {title_visual}. "
        f"Art style: {art_style}. "
        f"Color scheme: {color_palette}. "
        f"Composition: {composition}. "
        f"Atmosphere: {mood_desc}, {energy_desc}. "
        f"Genre feel: {category}{inst_desc}{use_hint}. "
        f"Professional album artwork, visually striking and unique. "
        f"Absolutely NO text, NO letters, NO words, NO numbers, NO typography anywhere in the image."
    )

    return prompt


# ═══════════════════════════════════════════════════════════════════
#  Image Processing
# ═══════════════════════════════════════════════════════════════════

def sanitize_filename(name: str) -> str:
    """Remove or replace characters invalid in file names."""
    return re.sub(r'[<>:"/\\|?*]', "_", name).replace(" ", "_")


def compress_to_target_kb(img: Image.Image, target_kb: int = 10) -> bytes:
    """Binary-search JPEG quality to hit ≈target_kb file size."""
    lo, hi = 1, 95
    best = None

    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=mid, optimize=True)
        data = buf.getvalue()
        size_kb = len(data) / 1024

        if size_kb <= target_kb:
            best = data
            lo = mid + 1        # try higher quality while still under limit
        else:
            hi = mid - 1        # too large, lower quality

    if best is None:
        # Even quality=1 exceeds target; use it anyway
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=1, optimize=True)
        best = buf.getvalue()

    return best


# ═══════════════════════════════════════════════════════════════════
#  Single Cover Generator
# ═══════════════════════════════════════════════════════════════════

def generate_single_cover(
    client: OpenAI,
    track: dict,
    output_dir: Path,
    rate_limiter: RateLimiter,
) -> str:
    """Generate one cover image. Returns a status string."""
    track_id = track["track_id"]
    title = track.get("title", "Untitled")
    safe_title = sanitize_filename(title)
    filename = f"{track_id}_{safe_title}.jpg"
    output_path = output_dir / filename

    # Resume support
    if output_path.exists():
        return f"SKIP {filename} (already exists)"

    prompt = build_image_prompt(track)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Respect rate limit
            rate_limiter.wait()

            response = client.images.generate(
                model=MODEL,
                prompt=prompt,
                n=1,
                size=GENERATE_SIZE,
                quality=QUALITY,
            )

            # Decode image from base64
            img_b64 = response.data[0].b64_json
            image_bytes = base64.b64decode(img_b64)

            # Resize to 360×360
            img = Image.open(io.BytesIO(image_bytes))
            img = img.convert("RGB")
            img = img.resize(IMAGE_SIZE, Image.LANCZOS)

            # Compress to target JPEG size
            jpeg_data = compress_to_target_kb(img, TARGET_KB)
            output_path.write_bytes(jpeg_data)

            size_kb = len(jpeg_data) / 1024
            return f"OK   {filename} ({size_kb:.1f} KB)"

        except Exception as e:
            err_msg = str(e)
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
                log.warning(
                    f"[Attempt {attempt}/{MAX_RETRIES}] {track_id} failed: {err_msg}  "
                    f"Retrying in {wait}s..."
                )
                time.sleep(wait)
            else:
                return f"FAIL {filename}: {err_msg}"

    return f"FAIL {filename}: exhausted retries"


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    # ---- Validate API key ----
    if not API_KEY:
        log.error("=" * 55)
        log.error("  OPENAI_API_KEY is not set!")
        log.error("  PowerShell:  $env:OPENAI_API_KEY = 'sk-...'")
        log.error("  CMD:         set OPENAI_API_KEY=sk-...")
        log.error("=" * 55)
        return

    # ---- Load tracks ----
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    log.info(f"Loaded {len(tracks)} tracks from {INPUT_JSON.name}")

    # ---- Prepare output directory ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Count existing (for resume) ----
    existing = 0
    for t in tracks:
        fname = f"{t['track_id']}_{sanitize_filename(t.get('title', 'Untitled'))}.jpg"
        if (OUTPUT_DIR / fname).exists():
            existing += 1
    remaining = len(tracks) - existing
    log.info(f"Already generated: {existing}  |  Remaining: {remaining}")

    if remaining == 0:
        log.info("All covers already generated! Nothing to do.")
        return

    # ---- Estimate time & cost ----
    cost_per_image = {"low": 0.011, "medium": 0.042, "high": 0.167}.get(QUALITY, 0.04)
    est_cost = remaining * cost_per_image
    est_minutes = remaining / REQUESTS_PER_MINUTE
    log.info(f"Estimated cost: ${est_cost:.2f}  |  Estimated time: ~{est_minutes:.0f} min")
    log.info(f"Rate limit: {REQUESTS_PER_MINUTE} RPM  |  Workers: {MAX_WORKERS}")
    log.info("-" * 55)

    # ---- Initialize ----
    client = OpenAI(api_key=API_KEY)
    limiter = RateLimiter(REQUESTS_PER_MINUTE)

    success = 0
    failed = 0
    skipped = 0
    start_time = time.time()

    # ---- Generate with thread pool ----
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                generate_single_cover, client, track, OUTPUT_DIR, limiter
            ): track
            for track in tracks
        }

        total = len(tracks)
        for i, future in enumerate(as_completed(futures), 1):
            track = futures[future]
            try:
                result = future.result()
            except Exception as e:
                result = f"FAIL {track['track_id']}: {e}"

            if result.startswith("OK"):
                success += 1
            elif result.startswith("SKIP"):
                skipped += 1
            else:
                failed += 1

            elapsed = time.time() - start_time
            rate = (success + skipped) / max(elapsed / 60, 0.01)
            log.info(
                f"[{i:>4}/{total}]  {result}  "
                f"({elapsed/60:.1f}m elapsed, ~{rate:.1f}/min)"
            )

    # ---- Summary ----
    total_time = time.time() - start_time
    log.info("=" * 55)
    log.info(f"  DONE in {total_time/60:.1f} minutes")
    log.info(f"  Success : {success}")
    log.info(f"  Skipped : {skipped}")
    log.info(f"  Failed  : {failed}")
    log.info(f"  Output  : {OUTPUT_DIR}")
    log.info("=" * 55)

    if failed > 0:
        log.info("TIP: Re-run this script to retry failed images (resume support).")


if __name__ == "__main__":
    main()
