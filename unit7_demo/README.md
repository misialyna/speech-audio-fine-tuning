---
title: Speech to Speech Translation EN PL
emoji: 🗣️
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 4.40.0
app_file: app.py
pinned: false
---

# Speech-to-Speech Translation: English -> Polish

Hugging Face Audio Course, Unit 7 hands-on assignment. English speech in, Polish speech out.
Uses Whisper (ASR) -> MarianMT (EN->PL translation) -> **facebook/mms-tts-pol** (pretrained
Polish TTS, no fine-tuning required).

This is intentionally independent of the Unit 6 notebook (`05_unit6_tts_finetune.ipynb`),
which trains a longer, custom Polish TTS model over several hours. Unit 7 only requires a
working demo, not a self-trained TTS component, so using a pretrained checkpoint lets this
assignment be completed without waiting on Unit 6. You can swap `TTS_MODEL_ID` in `app.py`
to your own `misialyna/speecht5_tts_voxpopuli_pl` checkpoint later, once Unit 6 finishes
training, to upgrade the demo's voice quality -- but it isn't required for the assignment.

## Deploy this as a Hugging Face Space

1. Go to huggingface.co/new-space
2. Owner: your account, name: e.g. `speech-to-speech-translation-en-pl`, SDK: **Gradio**,
   visibility: **Public** (required for the assignment to count)
3. Clone the empty Space repo locally, copy `app.py` and `requirements.txt` from this folder
   into it
4. `git add . && git commit -m "Initial demo" && git push`
5. Space will build automatically -- check the "Logs" tab if it fails

## Submit for assessment

Once the Space is live and public, go to:
https://huggingface.co/spaces/audio-course-u7-assessment

Provide your Space's repo id (e.g. `misialyna/speech-to-speech-translation-en-pl`) when prompted.
The assessment Space sends a sample audio file to your demo and checks the returned audio is
non-English. If it passes, you'll get a green check on the progress tracker.

## Upgrading to the Unit 6 model later (optional)

Once `05_unit6_tts_finetune.ipynb` finishes training and you have
`misialyna/speecht5_tts_voxpopuli_pl` on the Hub, swap the TTS section of `app.py` back to
SpeechT5 (see the git history of this file for the original SpeechT5-based version, or ask
for it to be regenerated) -- you'll also need a `speaker_embedding.npy` exported from that
notebook, as noted in its final cells.
