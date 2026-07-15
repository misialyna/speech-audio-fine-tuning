"""
HF Audio Course - Unit 7 hands-on assignment

Speech-to-speech translation demo: takes speech in language X (English here),
transcribes + translates it to text in language Y (Polish), then synthesises
Polish speech from that text.

Requirement: Y must be non-English. Polish satisfies this.

TTS model: uses the pretrained facebook/mms-tts-pol (Meta's Massively Multilingual
Speech project, Polish checkpoint) rather than waiting on the Unit 6 fine-tuned
SpeechT5 model -- this lets Unit 7 be completed independently of Unit 6's longer
training run. Swap TTS_MODEL_ID below to your own Unit 6 checkpoint later if you
want to upgrade the demo's voice quality.

Hardware: this Space runs on ZeroGPU (free, on-demand GPU). ZeroGPU requires
`import spaces` before `torch`, and any function that actually runs on the GPU
must be decorated with `@spaces.GPU`. Models are loaded on CPU at startup and
moved to CUDA only inside that decorated function, per ZeroGPU's usage pattern.

Deploy this as a Hugging Face Space (Gradio SDK). The Space MUST be public for
the assignment to count. After deploying, submit the Space's repo id
(e.g. "misialyna/speech-to-speech-translation-en-pl") at:
https://huggingface.co/spaces/audio-course-u7-assessment
"""

import spaces  # must be imported before torch on ZeroGPU Spaces

import gradio as gr
import numpy as np
import torch
from transformers import (
    pipeline,
    VitsModel,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

# Load everything on CPU at startup -- ZeroGPU only grants GPU access inside
# functions decorated with @spaces.GPU, so no CUDA calls belong up here.
asr_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base", device="cpu")

# Translation: bypassing pipeline("translation", ...) since this environment's
# transformers install doesn't register that task (KeyError: Unknown task translation).
TRANSLATION_MODEL_ID = "facebook/nllb-200-distilled-600M"
translation_tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_ID, src_lang="eng_Latn")
translation_model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL_ID)

# TTS: pretrained MMS-TTS Polish checkpoint, no fine-tuning required.
TTS_MODEL_ID = "facebook/mms-tts-pol"
tts_tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL_ID)
tts_model = VitsModel.from_pretrained(TTS_MODEL_ID)


@spaces.GPU
def speech_to_speech_translation(audio):
    device = "cuda"

    # ASR (English speech -> English text)
    asr_pipe.model.to(device)
    asr_pipe.device = torch.device(device)  # pipeline preprocessing also needs to know
    outputs = asr_pipe(audio, generate_kwargs={"task": "transcribe", "language": "english"})
    english_text = outputs["text"]

    # Translation (English text -> Polish text)
    translation_model.to(device)
    inputs = translation_tokenizer(english_text, return_tensors="pt").to(device)
    forced_bos_token_id = translation_tokenizer.convert_tokens_to_ids("pol_Latn")
    generated_tokens = translation_model.generate(
        **inputs, forced_bos_token_id=forced_bos_token_id, max_new_tokens=200
    )
    translated_text = translation_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

    # TTS (Polish text -> Polish speech)
    tts_model.to(device)
    tts_inputs = tts_tokenizer(translated_text, return_tensors="pt").to(device)
    with torch.no_grad():
        waveform = tts_model(**tts_inputs).waveform
    speech = waveform.squeeze().cpu().numpy()
    speech = (speech.astype(np.float32) * 32767).astype(np.int16)

    return tts_model.config.sampling_rate, speech


title = "Speech-to-Speech Translation: English -> Polish"
description = """
Demo pipeline: Whisper (ASR, English) -> NLLB-200 (EN->PL translation) ->
MMS-TTS Polish (TTS). Built for the Hugging Face Audio Course, Unit 7 hands-on assignment.
Runs on ZeroGPU.

Record yourself speaking English, or upload an audio clip, and get the Polish translation
spoken back to you.
"""

demo = gr.Blocks()

mic_translate = gr.Interface(
    fn=speech_to_speech_translation,
    inputs=gr.Audio(sources="microphone", type="filepath"),
    outputs=gr.Audio(label="Generated Speech", type="numpy"),
)

file_translate = gr.Interface(
    fn=speech_to_speech_translation,
    inputs=gr.Audio(sources="upload", type="filepath"),
    outputs=gr.Audio(label="Generated Speech", type="numpy"),
)

with demo:
    gr.Markdown(f"# {title}")
    gr.Markdown(description)
    gr.TabbedInterface([mic_translate, file_translate], ["Microphone", "Audio File"])

demo.launch()
