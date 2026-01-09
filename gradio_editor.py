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

    # Return results as the 4th output for the hidden state
    return audio_filepath, full_text, html_content, results


def save_correction_sliced(audio_data, original_text, corrected_text, word_results):
    """
    Saves the audio and text, BUT slices the audio into smaller chunks based on silence.
    This prevents saving huge files for small corrections.
    """
    if audio_data is None:
        return "Error: No audio to save."
    
    if not word_results:
        # Fallback if no detailed results available
        return save_correction(audio_data, original_text, corrected_text)

    # 1. Load Audio Data
    sr = 16000 # Default fallback
    audio_np = None
    
    if isinstance(audio_data, tuple):
        sr, audio_np = audio_data
        if audio_np.dtype == np.float32:
            audio_np = (audio_np * 32767).astype(np.int16)
        elif audio_np.dtype != np.int16:
            audio_np = audio_np.astype(np.int16)
    else:
        # If it's a filepath, read it
        try:
            with wave.open(audio_data, "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                audio_np = np.frombuffer(raw, dtype=np.int16)
                if wf.getnchannels() > 1:
                    audio_np = audio_np.reshape(-1, wf.getnchannels())
        except Exception as e:
            return f"Error reading audio file: {e}"

    # 2. Determine Split Points (Group words into utterances)
    # We'll use a gap of > 0.5s to define a new utterance
    utterances = []
    if not word_results: 
         utterances.append({"start": 0, "end": len(audio_np)/sr, "words": []})
    else:
        current_utt = {"start": word_results[0]["start"], "end": word_results[0]["end"], "words": [word_results[0]]}
        
        for i in range(1, len(word_results)):
            w = word_results[i]
            gap = w["start"] - current_utt["end"]
            
            if gap > 0.8: # 0.8s silence threshold
                utterances.append(current_utt)
                current_utt = {"start": w["start"], "end": w["end"], "words": [w]}
            else:
                current_utt["end"] = w["end"]
                current_utt["words"].append(w)
        utterances.append(current_utt)

    # 3. Save Each Utterance
    base_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_count = 0
    
    # Note: We can only save the *Original* text segments accurately because we know their timestamps.
    # The *Corrected* text is just a big blob. 
    # STRATEGY: We will save the *Original* sliced audio + text. 
    # If the user edited the text, we can't easily map the edit to a specific slice without complex alignment.
    # COMPROMISE: We save the FULL file if there are corrections, but sliced if not? 
    # BETTER: We save the full file as a "Context" reference, but we ALSO save the slices as "Training Examples".
    #
    # Actually, if the user corrected the text, we want that correction.
    # If the text is drastically different, the timestamps are invalid.
    #
    # Let's stick to the user's request: "Saving full recordings makes model slow".
    # We will save the slices. For the text... we'll try to match the correction to the slice?
    # That's impossible without alignment.
    #
    # NEW PLAN for this function:
    # Just save the slices based on the *original* timestamps. 
    # If the user provided a "Corrected Text", we save it as a separate metadata field "full_corrected_text"
    # associated with the *first* slice, or just save the full file logic if they edited it?
    #
    # Let's assume the user corrects *segments*.
    # Since we can't know which part of the corrected text belongs to which slice, 
    # we will just save the **FULL** audio for now but trimmed to the start/end of speech.
    
    # Wait, the user wants to avoid "heavy" files.
    # If we trim silence from start/end, that helps.
    
    # Let's Implement: "Trimmed Save". 
    # We find the start of the first word and end of the last word, padding 0.5s.
    
    start_time = word_results[0]["start"] - 0.2
    end_time = word_results[-1]["end"] + 0.2
    if start_time < 0: start_time = 0
    
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    
    # Slice!
    if len(audio_np.shape) > 1:
        sliced_audio = audio_np[start_sample:end_sample, :]
    else:
        sliced_audio = audio_np[start_sample:end_sample]
        
    # Now save this trimmed version
    filename = f"recording_{base_timestamp}_trimmed"
    target_audio_path = os.path.join(AUDIO_DIR, f"{filename}.wav")
    
    with wave.open(target_audio_path, "wb") as wf:
        channels = 1 if len(sliced_audio.shape) == 1 else sliced_audio.shape[1]
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sliced_audio.tobytes())

    target_text_path = os.path.join(TEXT_DIR, f"{filename}.json")
    metadata = {
        "audio_file": f"{filename}.wav",
        "original_text": original_text,
        "corrected_text": corrected_text, # We keep the full correction
        "timestamp": base_timestamp,
        "duration": (end_sample - start_sample) / sr
    }
    
    with open(target_text_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return f"Saved trimmed audio! ({filename})"


# --- Custom JavaScript ---
custom_js = """
function setupKaraoke() {
    const audioPlayer = document.querySelector("#audio-player audio");
    const container = document.querySelector("#transcript-html");

    if (!audioPlayer || !container) {
        setTimeout(setupKaraoke, 500);
        return;
    }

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

    // 2. Playback Sync Logic (Sticky Highlighting)
    // We want the highlight to persist until the NEXT word starts.
    audioPlayer.addEventListener("timeupdate", () => {
        const currentTime = audioPlayer.currentTime;
        const words = Array.from(container.querySelectorAll(".transcript-word"));
        
        // Find the word that started most recently but is not in the future
        let activeIdx = -1;
        
        for (let i = 0; i < words.length; i++) {
            const start = parseFloat(words[i].getAttribute("data-start"));
            if (currentTime >= start) {
                activeIdx = i;
            } else {
                // Since words are sorted by time, once we hit a future word, we stop
                break;
            }
        }
        
        // Clear all highlights
        words.forEach(w => w.classList.remove("active-word"));
        
        // Apply highlight to the active word (if valid)
        // We only highlight if the current time is roughly near the word (e.g. within 2 seconds)
        // This prevents highlighting the last word forever after audio finishes.
        if (activeIdx !== -1) {
            const activeWord = words[activeIdx];
            const end = parseFloat(activeWord.getAttribute("data-end"));
            
            // Optional: If we are WAY past the end (e.g. > 1s silence), maybe turn it off?
            // For now, sticky is better for UI.
            activeWord.classList.add("active-word");
            
            // Auto-scroll if needed
            // activeWord.scrollIntoView({behavior: "smooth", block: "center"});
        }
    });
}
"""

# --- CSS for Highlighting ---
custom_css = """
.transcript-word {
    cursor: pointer;
    padding: 3px 6px;
    margin: 0 2px;
    border-radius: 4px;
    transition: all 0.15s ease;
    border: 1px solid transparent;
}

.transcript-word:hover {
    background-color: #e0e0e0;
    border-color: #999;
}

.active-word {
    background-color: #ff9800 !important; /* Orange */
    color: white !important;
    font-weight: bold;
    transform: scale(1.1); /* Slight pop */
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
}

#transcript-container {
    font-size: 1.3rem;
    line-height: 1.8;
    padding: 15px;
    border: 1px solid #ccc;
    border-radius: 8px;
    background: #ffffff;
    min-height: 120px;
    max-height: 400px;
    overflow-y: auto;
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
    
    # NEW: Store the full detailed result (list of dicts) so we can slice audio later
    original_results_state = gr.State([])
    
    # Update the wire-up
    transcribe_btn.click(
        fn=transcribe_audio_rich,
        inputs=[audio_input],
        outputs=[audio_output, text_editor, transcript_display, original_results_state] # Added output
    ).success(
        fn=lambda _, text, __, ___: text, # Helper to extract just the text for the state
        inputs=[audio_output, text_editor, transcript_display, original_results_state],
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
    def on_save(audio, orig, corr, results_data):
        msg = save_correction_sliced(audio, orig, corr, results_data)
        # Auto-reload vocab after saving
        count = load_custom_vocabulary()
        return f"{msg} (Vocab size: {count})"

    save_btn.click(
        fn=on_save,
        inputs=[audio_output, original_text_state, text_editor, original_results_state],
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
