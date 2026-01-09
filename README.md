My first steps into exploring voice models:

Options suggested by Gemini:

- Whisper.cpp
- Vosk
- SenseVoice

Running Vosk directly from WSL was giving me issues accessing the microphone. The test_microphone.py file isn't working and will be deleted after committed to git.

What is currently working is using gradio, so the voice is recorded from the browser. However the model still has issues detecting some text.

To run in:
```shell
uv run gradio_vosk.py
```

Next steps:
Improving the model!
