# MR Academy notebooks for molab

Small marimo notebooks that do one kind of heavy work each, on molab's graphics card, while the teacher is at the
computer. They read jobs from a private storage (`inbox/`), do them one at a time, and put each result back at once
(`outbox/`). Nothing secret is in these files.

| Notebook | What it does |
|---|---|
| `transcribe.py` | Sound files to text (Whisper large-v3): `transcript.json`, `.txt`, `.srt` |

## How it is used
1. When MR Desk shows **Run on molab**, press it: the notebook opens.
2. If molab asks, turn on the GPU; leave the tab open and stay near the computer.
3. Close the tab when it says **Done, you can close this tab**. Results come back to MR Desk by themselves.

## Rules these notebooks keep
- Started by a person, in the marimo editor, with the person present; one sitting is at most two hours.
- No remote control, no other interface than marimo, no schedule, nothing that opens or clicks molab.
- If molab ever stops a notebook, it is not opened again until the reason is known.
- Secrets (`HF_TOKEN`, `HF_REPO`) live only in the notebook's Secrets panel.
- The outputs shown in the notebook are numbers only: no words from any recording.

## Set-up, once
1. Add this notebook to molab from its GitHub address (new notebook > from GitHub).
2. In the notebook's Secrets panel add `HF_TOKEN` (a fine-grained Hugging Face token: read and write on the one
   private dataset only) and `HF_REPO` (the dataset's name).
3. Give MR Desk the notebook's page: `molab_bridge.py url transcribe https://molab.marimo.io/...`

These files are made by `OS/tools/molab_bridge.py notebooks` from `OS/tools/molab_templates/`; change them there.
