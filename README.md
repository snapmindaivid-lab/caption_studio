# Caption Studio Pro

Real-time speech-to-text desktop app powered by Whisper — like YouTube captions on your screen.

## Setup

```bash
pip install -r requirements.txt
python caption_studio.py
```

## What's New vs Original

| Feature | Original | Pro Version |
|---|---|---|
| Whisper model sizes | base only | tiny / base / small / medium / large-v2 |
| Noise gate | fixed | adjustable slider |
| VAD filtering | no | yes (silence detection built-in) |
| Caption history | no | timestamped, scrollable, up to 200 entries |
| Export | no | TXT and SRT file export |
| Settings persistence | no | auto-saves to config.json |
| Tab-based UI | no | Controls / Style / Engine / History tabs |
| Live style preview | no | yes |
| Theme toggle | partial | full dark/light with tab theming |
| Translating | yes | yes (translate task) |
| Error handling | basic | fallback model + error log |
| Config save/load | no | yes |


"Licensed under GNU GPL v3 Copyright (C) 2026 NovaCode"