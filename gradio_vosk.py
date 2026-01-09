import gradio as gr
import wave
import json
import os
from vosk import Model, KaldiRecognizer

# --- 1. Load the Vosk Model ---
# Replace with your actual model folder name
MODEL_PATH = "/home/am/projects/mouthy/.vosk/vosk-model-small-pt-0.3"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Please download it from alphacephei.com/vosk/models"
    )

model = Model(MODEL_PATH)


def transcribe_audio(audio_filepath):
    if audio_filepath is None:
        return "No audio detected. Please record something!"

    # --- 2. Open the recorded file ---
    wf = wave.open(audio_filepath, "rb")

    # Vosk requires specific audio formats. Gradio's default is usually fine,
    # but we initialize the recognizer with the file's actual sample rate.
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)

    results = []

    # --- 3. Process the audio chunks ---
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            part = json.loads(rec.Result())
            results.append(part.get("text", ""))

    # Get the final bit of text
    final = json.loads(rec.FinalResult())
    results.append(final.get("text", ""))

    # Clean up and return
    full_text = " ".join(results).strip()
    return full_text if full_text else "[No speech recognized]"


# --- 4. Build the Gradio UI ---
demo = gr.Interface(
    fn=transcribe_audio,
    inputs=gr.Audio(sources=["microphone"], type="filepath", label="Record your voice"),
    outputs=gr.Textbox(label="Transcription Result"),
    title="Vosk Offline Speech-to-Text",
    description="Record audio in the browser and let the local Vosk model transcribe it inside WSL.",
)

if __name__ == "__main__":
    # In WSL, use share=True if you want to access it from a mobile device,
    # otherwise localhost:7860 will work in your Windows browser.
    demo.launch()
