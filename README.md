# Audio ML: Speech Recognition, Classification & Speech-to-Speech Translation

Three applied audio ML projects — fine-tuning speech/audio models and building an
end-to-end speech translation pipeline. Built while working through the Hugging Face
Audio Course; each project below is a complete, independently verifiable result: real
metrics, real models on the Hub, one live public demo.

## Results at a glance

| Project | Task | Model | Result | Links |
|---|---|---|---|---|
| Speech recognition | ASR fine-tuning | `whisper-tiny` on MINDS-14 (en-US) | **WER 0.295** | [Model](https://huggingface.co/misialyna/whisper-tiny-minds14-en-certificate) · [Notebook](notebooks/01_hf_certificate_assignment.ipynb) |
| Audio classification | Music genre classification | `distilhubert` on GTZAN | **88.17% accuracy** | [Model](https://huggingface.co/misialyna/distilhubert-finetuned-gtzan) · [Notebook](notebooks/04_unit4_gtzan_classification.ipynb) |
| Speech-to-speech translation | End-to-end pipeline (ASR → MT → TTS) | Whisper + NLLB-200 + MMS-TTS | **Live demo, EN → PL** | [Try it](https://huggingface.co/spaces/misialyna/speech-to-speech-translation-en-pl) · [Code](unit7_demo/app.py) |

## Speech recognition — Whisper fine-tuned on MINDS-14

Fine-tuned `openai/whisper-tiny` for intent-classification-style ASR on the English (en-US)
subset of MINDS-14. Normalized WER of **0.295** on the held-out set, using
`load_best_model_at_end` to select the best checkpoint across training.

The notebook covers the full pipeline: dataset loading and preprocessing, a custom
`DataCollatorSpeechSeq2SeqWithPadding`, WER computation via `evaluate`, and pushing the
final model to the Hub with full training metadata.

## Audio classification — DistilHuBERT fine-tuned on GTZAN

Fine-tuned `ntu-spml/distilhubert` for 10-way music genre classification on GTZAN,
reaching **88.17% accuracy** — above the standard 87% benchmark for this task, and
meaningfully above the ~83% baseline typically reported for this model/dataset pair.

Two things made the difference over a naive fine-tune:
- **Data augmentation via segmentation**: each 30-second clip is split into short
  (4-second) training segments, multiplying the effective training set size on an
  otherwise very small dataset (~900 tracks).
- **Full-context evaluation**: segments are used only for training — evaluation runs
  on the complete 30-second clip, since genre classification is meaningfully harder
  (and less representative of real usage) on a short window than on the full recording.

## Speech-to-speech translation — live demo

A public Gradio Space that takes English speech (microphone or file upload), transcribes
it with Whisper, translates the text to Polish with NLLB-200, and synthesizes the Polish
translation with MMS-TTS. Runs on Hugging Face's ZeroGPU (on-demand free GPU).

**[Try the live demo →](https://huggingface.co/spaces/misialyna/speech-to-speech-translation-en-pl)**

Pipeline:
```
English audio → Whisper (ASR) → English text
              → NLLB-200 (MT) → Polish text
              → MMS-TTS (TTS) → Polish audio
```

## Stack

Python, PyTorch, Hugging Face `transformers` / `datasets` / `evaluate`, Gradio, trained on
Google Colab (T4 GPU), deployed on Hugging Face Spaces (ZeroGPU).
