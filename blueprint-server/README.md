# Nocturne Resonance — YouTube & Audio Blueprint Server

Turns any **YouTube link** (or audio file) into a **Nocturne Resonance Teacher Blueprint** (`.nocturne.json`) with:
- Octave-locked vocal pitch contour
- Real `H1–H2/H3` Chest / Mix / Head vertical register curtains + Hard Flip vs. Soft Blend markers
- Natural breath gates
- Word-level synced lyrics (via **Whisper** or YouTube captions)
- Optional **Demucs vocal isolation** + **karaoke instrumental backing track**

---

## 1. Quick Start on Your Mac / Linux Computer (Connects to Your iPhone in 1 Tap!)

Because GitHub Pages runs on HTTPS, iPhone Safari requires an HTTPS server URL. Use `--tunnel` to get a free instant HTTPS URL (no Cloudflare account required):

```bash
cd blueprint-server
chmod +x start.sh

# Fast mode (YouTube audio + captions + pitch/register engine):
./start.sh --tunnel

# Studio Pro mode (adds Demucs vocal isolation + Whisper word-synced lyrics + karaoke backing track):
./start.sh --pro --tunnel
```

Once started, `start.sh` prints a 1-tap link like:
`https://atmoon25.github.io/Nocturne-renosance/?server=https://xxxx.trycloudflare.com`

Open that link on your iPhone — Nocturne Resonance auto-connects and you can paste any YouTube URL right in **Studio Menu → Create a Teacher Blueprint**.

> **Tip if YouTube asks to sign in:** Export or read your browser cookies by setting:
> `export NOCTURNE_YT_COOKIES_BROWSER=chrome` (or `safari` / `firefox`) before running `./start.sh`.

---

## 2. Generate a Standalone `.nocturne.json` Blueprint File (Zero Server Needed on Phone!)

You can also generate a tiny (~15 KB) Blueprint file from the command line and import it on your iPhone anytime (even offline):

```bash
python blueprint_engine.py "https://www.youtube.com/watch?v=VIDEO_ID" --start 30 --duration 45 -o song.nocturne.json
```

Then open Nocturne Resonance on your phone → **Studio Menu → Import `.json`**.

---

## 3. Optional Cloud Deployment (Docker / Hugging Face Spaces / Render / Fly.io)

A ready-to-deploy `Dockerfile` is included:

```bash
# Lightweight build:
docker build -t nocturne-blueprint-server .
docker run -p 7860:7860 nocturne-blueprint-server

# Studio Pro build (Demucs + faster-whisper):
docker build --build-arg INSTALL_PRO=1 -t nocturne-blueprint-server-pro .
```

Paste your deployed HTTPS URL into Nocturne Resonance → **Studio Menu → Server Settings** (`Connect Server`).
