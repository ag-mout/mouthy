import gradio as gr
import wave
import json
import os
import shutil
import datetime
import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

# Set Vosk log level to silence it a bit
SetLogLevel(-1)

# --- Configuration ---
# Replace with your actual model folder name
MODEL_PATH = "/home/am/projects/mouthy/.vosk/vosk-model-small-pt-0.3"
DATASET_DIR = "dataset"
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
TEXT_DIR = os.path.join(DATASET_DIR, "text")

# Ensure dataset directories exist
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Please download it from alphacephei.com/vosk/models"
    )

print(f"Loading model from {MODEL_PATH}...")
model = Model(MODEL_PATH)
print("Model loaded.")

# Global variable to hold custom phrases
CUSTOM_VOCAB = []

def load_custom_vocabulary():
    """
    Scans the dataset/text directory for corrected texts and updates the global vocabulary.
    Returns the number of phrases loaded.
    """
    global CUSTOM_VOCAB
    phrases = set()
    
    if not os.path.exists(TEXT_DIR):
        return 0

    for filename in os.listdir(TEXT_DIR):
        if filename.endswith(".json"):
            try:
                with open(os.path.join(TEXT_DIR, filename), "r", encoding="utf-8") as f:
                    data = json.load(f)
                    text = data.get("corrected_text", "").strip()
                    if text:
                        phrases.add(text)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    
    # Sort for consistency
    CUSTOM_VOCAB = sorted(list(phrases))
    print(f"Loaded {len(CUSTOM_VOCAB)} custom phrases.")
    return len(CUSTOM_VOCAB)

# Initial load
load_custom_vocabulary()

import difflib

# ... (existing imports and config) ...

def compute_diff(original, corrected):
    """
    Computes the diff between original and corrected text for HighlightedText component.
    """
    if not original:
        return [(corrected, None)]
    
    # Simple word-level diff
    s = difflib.SequenceMatcher(None, original.split(), corrected.split())
    diff = []
    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == 'equal':
            diff.append((" ".join(original.split()[i1:i2]) + " ", None))
        elif tag == 'replace':
            diff.append((" ".join(original.split()[i1:i2]) + " ", "removed"))
            diff.append((" ".join(corrected.split()[j1:j2]) + " ", "added"))
        elif tag == 'delete':
            diff.append((" ".join(original.split()[i1:i2]) + " ", "removed"))
        elif tag == 'insert':
            diff.append((" ".join(corrected.split()[j1:j2]) + " ", "added"))
            
    return diff

def transcribe_audio_rich(audio_filepath):
    """
    Transcribes audio and returns both a plain text string and a 
    rich HTML representation with word-level metadata.
    """
    if audio_filepath is None:
        return None, "No audio detected.", ""

    wf = wave.open(audio_filepath, "rb")
    
    # Initialize recognizer with word timestamps enabled
    # If we have custom vocab, we inject it here.
    # Note: Vosk accepts a JSON list of strings as the grammar.
    if CUSTOM_VOCAB:
        rec = KaldiRecognizer(model, wf.getframerate(), json.dumps(CUSTOM_VOCAB, ensure_ascii=False))
    else:
        rec = KaldiRecognizer(model, wf.getframerate())
        
    rec.SetWords(True)

    results = []
    
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            part = json.loads(rec.Result())
            if "result" in part:
                results.extend(part["result"])

    final = json.loads(rec.FinalResult())
    if "result" in final:
        results.extend(final["result"])

    wf.close()

    # If no words were detected
    if not results:
        return audio_filepath, "[No speech recognized]", "<p>No speech recognized</p>"

    # Build the full text
    full_text = " ".join([w["word"] for w in results])

    # Build the HTML for the interactive player
    # We create a span for each word with data-start and data-end attributes
    html_parts = []
    for word_data in results:
        word = word_data["word"]
        start = word_data["start"]
        end = word_data["end"]
        conf = word_data.get("conf", 1.0)
        
        # Color code low confidence words (e.g., confidence < 0.7)
        style = ""
        if conf < 0.7:
            style = "color: #d32f2f;" # Reddish for low confidence

        span = f'<span class="transcript-word" data-start="{start}" data-end="{end}" style="{style}">{word}</span>'
        html_parts.append(span)
    
    html_content = f'<div id="transcript-container">{" ".join(html_parts)}</div>'

    return audio_filepath, full_text, html_content


def save_correction(audio_data, original_text, corrected_text):
    """
    Saves the audio and the corrected text to the dataset folder.
    Handles both filepath string and numpy tuple inputs.
    """
    if audio_data is None:
        return "Error: No audio to save."
    
    if not corrected_text.strip():
        return "Error: Text is empty."

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"recording_{timestamp}"
    
    # 1. Save Audio
    target_audio_path = os.path.join(AUDIO_DIR, f"{filename}.wav")
    
    if isinstance(audio_data, tuple):
        # Gradio passes (sample_rate, numpy_data)
        sr, data = audio_data
        
        # Ensure data is in the right format for wave (int16)
        # Gradio audio is often float32 or int16
        if data.dtype == np.float32:
            # Scale -1.0 to 1.0 -> -32768 to 32767
            data = (data * 32767).astype(np.int16)
        elif data.dtype != np.int16:
            # Attempt cast if other type
            data = data.astype(np.int16)
            
        with wave.open(target_audio_path, "wb") as wf:
            # Handle Mono vs Stereo
            channels = 1
            if len(data.shape) > 1:
                channels = data.shape[1]
                
            wf.setnchannels(channels)
            wf.setsampwidth(2) # 16-bit
            wf.setframerate(sr)
            wf.writeframes(data.tobytes())
            
    elif isinstance(audio_data, str):
        # Gradio passes a filepath
        shutil.copy(audio_data, target_audio_path)
    else:
        return f"Error: Unknown audio data format: {type(audio_data)}"
    
    # 2. Save Metadata/Text
    # We'll save a JSON file containing the text and metadata
    target_text_path = os.path.join(TEXT_DIR, f"{filename}.json")
    metadata = {
        "audio_file": f"{filename}.wav",
        "original_text": original_text,
        "corrected_text": corrected_text,
        "timestamp": timestamp
    }
    
    with open(target_text_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return f"Saved! ({filename})"


# --- Custom JavaScript ---
custom_js = """
function setupKaraoke() {
    const audioPlayer = document.querySelector("#audio-player audio");
    const container = document.querySelector("#transcript-html");

    if (!audioPlayer || !container) {
        setTimeout(setupKaraoke, 500);
        return;
    }

    // Use a flag to avoid multiple listeners
    if (window.karaokeInitialized) return;
    window.karaokeInitialized = true;

    console.log("Initializing Karaoke Mode...");

    // 1. Click-to-Seek Logic (Delegated to container)
    container.addEventListener("click", (e) => {
        const wordSpan = e.target.closest(".transcript-word");
        if (wordSpan) {
            const start = parseFloat(wordSpan.getAttribute("data-start"));
            audioPlayer.currentTime = start;
            audioPlayer.play();
        }
    });

    // 2. Playback Sync Logic
    audioPlayer.addEventListener("timeupdate", () => {
        const currentTime = audioPlayer.currentTime;
        const words = container.querySelectorAll(".transcript-word");
        
        words.forEach(word => {
            const start = parseFloat(word.getAttribute("data-start"));
            const end = parseFloat(word.getAttribute("data-end"));
            
            if (currentTime >= start && currentTime <= end) {
                word.classList.add("active-word");
            } else {
                word.classList.remove("active-word");
            }
        });
    });
}
"""

# --- CSS for Highlighting ---
custom_css = """
.transcript-word {
    cursor: pointer;
    padding: 2px 4px;
    border-radius: 4px;
    transition: background-color 0.1s;
}

.transcript-word:hover {
    background-color: #e0e0e0;
}

.active-word {
    background-color: #ffeb3b; /* Yellow highlight */
    font-weight: bold;
    color: black !important;
}

#transcript-container {
    font-size: 1.2rem;
    line-height: 1.6;
    padding: 10px;
    border: 1px solid #ccc;
    border-radius: 8px;
    background: #f9f9f9;
    min-height: 100px;
}
"""

with gr.Blocks(css=custom_css, title="Mouthy Editor") as demo:
    gr.Markdown("# Mouthy: Speech Recognition Editor")
    gr.Markdown("Record or upload audio, click words to correct them, and save to your dataset.")

    with gr.Row():
        with gr.Column(scale=1):
            # Input: Microphone
            audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Input Audio")
            transcribe_btn = gr.Button("Transcribe", variant="primary")
        
        with gr.Column(scale=2):
            # Output: Interactive Player & Editor
            
            # We assign an ID 'audio-player' to the output audio so JS can find it
            # Note: Gradio's Audio component renders an <audio> tag internally
            audio_output = gr.Audio(label="Playback", interactive=False, elem_id="audio-player")
            
            # The interactive transcript
            transcript_display = gr.HTML(label="Interactive Transcript", elem_id="transcript-html")
            
            # The editable text box
            text_editor = gr.Textbox(label="Corrected Text (Edit here)", lines=4, interactive=True)
            
            # Diff View
            diff_view = gr.HighlightedText(
                label="Changes (Original vs Correction)",
                combine_adjacent=True,
                show_legend=True,
                color_map={"removed": "red", "added": "green"}
            )
            
            save_btn = gr.Button("Save Correction", variant="secondary")
            status_msg = gr.Label(label="Status")

    # Event Wiring
    transcribe_btn.click(
        fn=transcribe_audio_rich,
        inputs=[audio_input],
        outputs=[audio_output, text_editor, transcript_display],
        js=f"() => {{ {custom_js}; setupKaraoke(); }}" 
    )

    # Re-run JS when audio changes to ensure listeners are attached
    audio_output.change(fn=None, js=f"() => {{ {custom_js}; setupKaraoke(); }}")

    save_btn.click(
        fn=save_correction,
        inputs=[audio_output, transcript_display, text_editor], # Note: transcript_display passed just to match arg count if needed, but we really need the original text logic. Let's fix inputs.
        outputs=[status_msg]
    )
    
    # We need to pass the *original* text to the save function if we want to log it.
    # However, 'transcript_display' is HTML. 
    # Let's use a hidden state to store the raw original text.
    original_text_state = gr.State("")
    
    # Update the wire-up
    transcribe_btn.click(
        fn=transcribe_audio_rich,
        inputs=[audio_input],
        outputs=[audio_output, text_editor, transcript_display]
    ).success(
        fn=lambda _, text, __: text, # Helper to extract just the text for the state
        inputs=[audio_output, text_editor, transcript_display],
        outputs=[original_text_state]
    ).success(
        fn=compute_diff,
        inputs=[original_text_state, text_editor],
        outputs=[diff_view]
    ).success(
        fn=None, js=f"() => {{ {custom_js}; setupKaraoke(); }}" # Load JS after data is ready
    )

    # Real-time diff update when editing
    text_editor.change(
        fn=compute_diff,
        inputs=[original_text_state, text_editor],
        outputs=[diff_view]
    )
    
    # Save Handler
    def on_save(audio, orig, corr):
        msg = save_correction(audio, orig, corr)
        # Auto-reload vocab after saving
        count = load_custom_vocabulary()
        return f"{msg} (Vocab size: {count})"

    save_btn.click(
        fn=on_save,
        inputs=[audio_output, original_text_state, text_editor],
        outputs=[status_msg]
    )
    
    # Improve Model (Reload Vocab) Button
    with gr.Row():
         improve_btn = gr.Button("Reload Model with Corrections", variant="secondary")
         
    improve_btn.click(
        fn=lambda: f"Model updated. Loaded {load_custom_vocabulary()} phrases.",
        inputs=[],
        outputs=[status_msg]
    )

if __name__ == "__main__":
    demo.launch()
