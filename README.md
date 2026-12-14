# live-click

Say what to click, and it gets clicked. macOS only.

Hold **space** and say something like "click the send button". When you let go:

1. Local whisper (MLX on Apple silicon) turns your speech into text.
2. A screenshot of the main display goes to **Jev** on OpenRouter. The first pass finds the element. The second pass checks the box, whether you really meant to click, and whether the click can be undone.
3. If the click is safe, the centre of the box is clicked. If it can't be undone, the overlay shows a `?` and nothing is clicked.

A glass overlay shows what's happening at each step.

> Every check sends a screenshot of your main display to OpenRouter.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and an OpenRouter API key.

```sh
uv sync
cp .env.example .env.local   # then put your OPENROUTER_API_KEY in it
```

The first run downloads `whisper-large-v3-turbo` (~1.6 GB).

Give the terminal app you run this from these permissions in **System Settings → Privacy & Security**:

- **Microphone**
- **Screen Recording**: without it, screenshots show only the desktop.
- **Accessibility** (and **Input Monitoring**): without them, the space key can't be watched and clicks are silently dropped.

After changing a permission, quit the terminal app and open it again.

## Run

```sh
uv run live-click --dry-run   # shows what it would click, never clicks
uv run live-click             # really clicks
uv run live-click --confirm-all   # asks y/N before every click
```

To stop: press **q**, press **Ctrl-C**, or move the mouse into the top-left corner of the screen.

While it runs, plain space is blocked for other apps (Cmd/Ctrl/Option+space still work). For hands-free use, run `--auto-listen`, which sends a command whenever you pause. Run `uv run live-click --help` to see all options.

## Configuration

These go in your environment or `.env.local`:

| Variable | Default |
| --- | --- |
| `OPENROUTER_API_KEY` | required |
| `OPENROUTER_MODEL` | `typesafe/jev-1.14` |
| `OPENROUTER_DECISION_THRESHOLD` | `0.5` |
| `OPENROUTER_TIMEOUT` | |
| `LIVE_CLICK_ASR_BACKEND` | `auto` (`mlx`, `transformers`, `off`) |
| `LIVE_CLICK_ASR_MLX_MODEL` | `mlx-community/whisper-large-v3-turbo` |
| `LIVE_CLICK_ASR_MODEL` | `openai/whisper-small` (transformers backend) |
