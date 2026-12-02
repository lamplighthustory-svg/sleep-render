# sleep-render

Cloud renderer for long ambient sleep videos (tanpura + bansuri + rain, night-window visual).
Everything is synthesized from code: no samples, no third-party music.

Edit `job/job.json` and push. GitHub Actions then:

1. **video**: renders a seamless loop (`render/video.py`, default 10 s at 1080p24)
2. **audio**: synthesizes `audio_minutes` of unique audio in 10-minute pieces, joined with crossfades into a seamless loop (`render/audio.py`)
3. **mux**: loops both to `hours` and uploads the artifact `final` (`<name>.mp4` + `<name>.png`)

| field | meaning |
|---|---|
| `name` | output file name |
| `scene` | `lake` (dreamy moonlit lotus lake, `render/lake.py`) or `window` (night window + diya, `render/video.py`) |
| `hours` | final video length |
| `audio_minutes` | unique audio before it loops (60 is a good default) |
| `seed` | changes stars, hills, rain, and the whole melody |
| `raag` | `bhupali`, `durga` or `yaman` |
| `sa` | tonic in Hz (130.81 = C, 138.59 = C#, 146.83 = D) |
| `loop_seconds` | visual loop length |
