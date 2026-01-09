# Transcription Editor Plan & Status

## Current Status (Completed Features)
*   **Vosk Integration:** Real-time transcription using the local Portuguese model.
*   **Interactive Transcript:** `gr.HTML` component rendering words as clickable `<span>` elements.
*   **Audio Sync:** Custom JS syncing audio playback with word highlighting (Karaoke mode).
*   **Diff View:** Visualizing changes between original and corrected text.
*   **Vocab Adaptation:** "Improve Model" button that reloads the recognizer with a grammar built from saved corrections.
*   **Data Saving:** Exports audio (WAV) and metadata (JSON) to `dataset/`.

## Open Issues & Feedback
1.  **Saving Granularity:** Currently saves the *entire* recording.
    *   *User Concern:* This might make the model slower/heavier/error-prone if we feed it 30s of audio for a 2s correction.
    *   *Requirement:* Needs to save only the relevant audio segment matching the text, or we need a way to slice it.
2.  **Highlighting Visibility:** User reported "can't see matching audio highlighted".
    *   *Cause:* Likely narrow time windows (words are short) or CSS issues.
    *   *Fix:* Smarter JS logic (latching) and more aggressive CSS.

## Strategic Review: Gradio vs. Others
*   **Question:** Is Gradio still the right tool given the need for precise audio slicing and complex "text-to-audio-segment" mapping?
*   **Analysis:**
    *   **Gradio Pros:** Fast prototyping, Python-native, "good enough" for simple full-file transcription.
    *   **Gradio Cons:** 
        *   **No native Audio Waveform Editor:** We can't easily drag-to-select a region in the standard `gr.Audio` component.
        *   **State Management:** Syncing a specific text selection (e.g., "words 5-10") to a specific audio slice (e.g., "3.5s - 6.2s") is hard without a custom frontend framework (React/Vue).
    *   **Alternative (Argilla/Label Studio):**
        *   **Label Studio:** Has a native "Audio Transcription" interface with regions. You drag a box on the waveform, and type the text for *that box*. This solves the "saving full recording" issue perfectly (each region is a datum).
        *   **Argilla:** Good for text, but its audio UI is less "region-based" than Label Studio's.

## Proposed Path Forward

### Option A: Stick with Gradio (Fastest Fix)
1.  **Fix Highlighting:** Improve JS/CSS.
2.  **Fix Saving:** 
    *   Instead of "Save", we implement "Save Segments".
    *   Since we have word timestamps, we can programmatically slice the WAV file into sentence-chunks (e.g., split by silence > 0.5s) and save those as individual files.
    *   This keeps the dataset clean (short clips) without needing a complex UI.

### Option B: Pivot to Label Studio (Better Long Term)
1.  Spin up a local Label Studio instance (Docker/Pip).
2.  Write a script to pre-populate it with Vosk predictions.
3.  Use their UI for precise region slicing.
4.  Export from there to train Vosk.

**Decision:** The user asked to "revisit".
*   *My Recommendation:* Stick with Gradio for *one more iteration* to try the **"Auto-Slice"** approach. It avoids the massive overhead of learning/hosting Label Studio. If "Auto-Slice" fails to meet the need, then we pivot.

## Next Steps (Gradio Path)
1.  **Improve Highlighting:** Make it "sticky" (highlight stays until next word starts).
2.  **Implement Auto-Slicing:** 
    *   When saving, don't just dump the file.
    *   Logic: Group words into "utterances" (gaps > X ms).
    *   Save each utterance as a separate small .wav + .txt pair.
    *   This solves the "heavy data" problem.
