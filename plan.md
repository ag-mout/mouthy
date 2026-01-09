# Transcription Editor Plan

## Core Requirements
1. **Click-to-Seek:** Click a word in the text to jump the audio player to that timestamp.
2. **Karaoke Mode:** Highlight the current word in the text as the audio plays.
3. **Modification Tracking:** Visually distinguish modified text from the original prediction.
4. **Dataset Export:** Save the corrected text and audio in a format ready for model retraining (importable by the recognizer).

## Proposed Enhancements
1. **Confidence Heatmap:** Visual indication of low-confidence words (e.g., opacity or color) to guide the reviewer.
2. **Playback Speed:** Controls to slow down/speed up audio.
3. **Shortcuts:** Hotkeys for Play/Pause and navigation.

## Implementation Strategy (Gradio Prototype)

### 1. Backend: Data Extraction
*   Enable `rec.SetWords(True)` in Vosk.
*   Extract word-level timestamps: `[{ "word": "example", "start": 0.5, "end": 0.9, "conf": 0.95 }, ...]`

### 2. Frontend: Custom HTML/JS Component
*   **Transcript Rendering:** Use `gr.HTML` to render words as `<span>` elements with `data-start` and `data-end` attributes.
*   **Interaction (JS):**
    *   `onclick` on spans -> updates Audio element `currentTime`.
    *   `ontimeupdate` on Audio -> toggles `.active` class on corresponding spans.

### 3. Modification & Diffing
*   **Split View:**
    *   Top: Clickable/highlightable HTML transcript (Original).
    *   Bottom: Editable `gr.Textbox` (Correction).
*   **Visualizing Changes:** Use a diff algorithm to show what changed between the Original and the Correction.

### 4. Saving
*   Structure:
    *   `dataset/audio/filename.wav`
    *   `dataset/metadata.jsonl`: `{"audio": "filename.wav", "text": "corrected text...", "original_vosk": [...]}`

---

## Research Task: Existing Tools
*   **Goal:** Evaluate if an off-the-shelf tool like **Argilla** (or Label Studio, Prodigy) is a better fit than building a custom Gradio interface.
*   **Key Comparison Points:** Audio support, timestamp alignment features, ease of local setup, Retraining workflow integration.

## Existing Tools Analysis (Argilla & Others)

### Argilla
*   **Pros:**
    *   Specifically designed for NLP and AI model improvement.
    *   Supports multimodal datasets (Text + Audio).
    *   "Human-in-the-loop" focus aligns perfectly with the goal of improving the recognizer.
    *   Integrates with Hugging Face, making it easy to share/version datasets.
*   **Cons:**
    *   Might be overkill for a simple local script.
    *   Setup involves a server component (though Docker/Hugging Face Spaces makes this easier).
    *   Specific "Karaoke mode" (word-level audio syncing) might not be a default out-of-the-box UI component and might require custom configuration or be less "tight" than a custom Gradio JS script.

### Other Options
*   **Label Studio:** Very powerful, supports audio regions and transcription. Good alternative if Argilla feels too text-focused.
*   **Prodigy:** Excellent commercial tool, scriptable, but not open source.
*   **Custom Gradio (Current Plan):**
    *   **Pros:** precise control over the UI interaction (the click-to-seek and karaoke features), lightweight (just Python + a library), no external server/database to manage.
    *   **Cons:** Re-inventing the wheel for data management/saving.

### Recommendation
For the specific requirement of **"Click text and hear matching audio"** and **"Move audio time guide line and highlight matching text"** (Karaoke mode), a **custom Gradio interface** is likely the fastest way to get exactly that interaction without fighting a larger platform's UI constraints. Argilla is great for *managing* the data, but might not have the precise interactive audio player widget described without custom development.

**Decision:** Proceed with the custom Gradio prototype as it directly addresses the specific UI interaction requirements.