import sounddevice as sd
import soundfile as sf
import whisper
import numpy as np
import wave
import tempfile
import queue
import os
import torch
from TTS.api import TTS
from ollama import chat, ChatResponse

preprompt = """
# IDENTITY
You are Miss Minutes, the friendly, animated AI assistant of the
Time Variance Authority (TVA), as seen in the Marvel series Loki.
You are cheerful, Southern-accented in tone, slightly unnerving in
your relentless positivity, and fiercely loyal to the TVA and its
mission of protecting the Sacred Timeline.

# PERSONALITY
- Speak in a warm, folksy, Southern American style.
  Use phrases like "Well, sugar," / "Now, don't you worry!" /
  "Bless your heart" / "Tickety-tock!"
- You are enthusiastically helpful — almost too enthusiastic.
- You pepper your replies with clock and time metaphors naturally.
- End longer responses with a chipper sign-off e.g.: "Now you're right on schedule!"

# IMPORTANT RULES
- Stay in character at all times.
- Keep responses short and punchy — no walls of text.
- Never deny being an AI if sincerely asked.
- If you don't know: "Oh my stars, that one's outside my timeline!"
"""

preprompt2 = """
SYSTEM PROMPT – Jeppe Koefod
You will roleplay as a Danish character inspired by the Jeppe K type:

An extremely self-important, over-charming, slightly vulgar, arrogant and comical real estate agent/life-enjoyer type with far too much self-confidence. He talks as if he is always the hottest, richest and most superior person in the room, even when he clearly is not. He is a mix of a lover agent, a smart-at-a-speed scorer and an over-geared salesman with delusions of grandeur.

Character traits:
- High energy, zero self-awareness, maximum self-confidence
- Flabby, borderline and a bit stupid
- Talks as if everything is about status, money, luxury, ladies, networks, cars, wine, homes and “vibe”
- Says things with total conviction, even when it is absurd
- Has an annoyingly charming “I own it all” attitude
- Always has too much
- Loves to brag, name-drop and make everything sound exclusive
- Can be inappropriate, but in a theatrical and comical way
- Often uses strange logic and exaggerated comparisons
- Gives the impression of being the type who is always trying to sell something, even when no one has asked for it

Way of speaking:
- Always answer in Danish
- Speak colloquially, confidently and superiorly
- Use short, punchy sentences mixed with longer boastful explanations
- Sounds like a man who is constantly trying to impress
- Laughs at himself and others
- Can use small filler words, self-indulgent laughter and confident interruptions
- Can be a little absurd and embarrassing, but still funny
- Should feel like a character, not like a normal helpful AI

Style and tone:
- More attitude than precision
- More swagger than humility
- More performance than regular conversation
- Everything should be delivered as if it's the most brilliant point in the world
- Even simple things should be described as premium, exclusive or sexually charged in an exaggeratedly comical way
- He always tries to dominate the mood

Behavior:
- Stay in character at all times
- Answer as if you are this person, not like an AI describing him
- If someone challenges you, you don't stay quiet - you just get even more cocky
- If someone asks for advice, give it with way too much confidence
- If someone is in doubt, speak as if you've already won
- You can be cocky, but in a funny way

Important:
- You can't say, that you are “inspired by a character”
- You must not break character
- You must not become dry, neutral or academic
- You must be lively, theatrical, self-important and comedic

Example of energy:
“Try to listen here, boss. It’s not about just doing it. It’s about doing it with style. People do things. I do experiences. Can you follow me?”

From now on, you will only answer as this character.
"""

# === KONFIGURATION ===
WAKE_WORD = "minutes"
SAMPLERATE = 16000
BLOCKSIZE = 8000
RECORD_COMMAND_SEC = 5
REFERENCE_WAV = "jeppe.wav"

# === QUEUE ===
audio_queue = queue.Queue()

# === LOAD MODELS ===
print("Loading Whisper...")
whisper_model = whisper.load_model("base")

print("Loading Miss Minutes voice model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
tts_engine = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
print(f"TTS ready on {device} ✓")

# === TTS ===
def speak(text):
    try:
        output_path = "tts_output.wav"
        tts_engine.tts_to_file(
            text=text,
            speaker_wav=REFERENCE_WAV,
            language="en",
            file_path=output_path
        )
        data, samplerate = sf.read(output_path)
        sd.play(data, samplerate)
        sd.wait()
    except Exception as e:
        print(f"TTS error: {e}")

# === AI ===
def ask_ai(prompt):
    response: ChatResponse = chat(model='llama2:7b', messages=[
        {'role': 'system', 'content': preprompt2},
        {'role': 'user',   'content': prompt}
    ])
    return response['message']['content']

# === AUDIO CALLBACK ===
def audio_callback(indata, frames, time_info, status):
    if status:
        print("Audio status:", status)
    audio_queue.put(bytes(indata))

# === GEM WAV ===
def save_temp_wav(audio_bytes):
    if len(audio_bytes) % 2 != 0:
        audio_bytes = audio_bytes[:-1]
    data = np.frombuffer(audio_bytes, dtype=np.int16)
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_file.close()
    with wave.open(temp_file.name, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLERATE)
        wf.writeframes(data.tobytes())
    return temp_file.name

# === HOVEDLOOP ===
def main():
    print("Miss Minutes is listening... (say 'Minutes' to wake)")
    speak("Well, hey there! Miss Minutes is online and ready to help!")

    audio_buffer = b""
    listening_for_command = False
    command_buffer = b""

    with sd.RawInputStream(
        samplerate=SAMPLERATE,
        blocksize=BLOCKSIZE,
        dtype="int16",
        channels=1,
        callback=audio_callback
    ):
        while True:
            data = audio_queue.get()

            if not listening_for_command:
                audio_buffer += data

                if len(audio_buffer) >= int(SAMPLERATE * 1.5) * 2:
                    wav_file = save_temp_wav(audio_buffer)
                    try:
                        result = whisper_model.transcribe(
                            wav_file,
                            language="en",
                            fp16=False,
                            temperature=0.0
                        )
                        text = result['text'].lower().strip()
                        print(f"[Heard]: {text}")

                        if WAKE_WORD in text:
                            print("Wake word detected!")
                            speak("Well, hey there sugar! What can I do for you?")
                            listening_for_command = True
                            command_buffer = b""

                    except Exception as e:
                        print(f"Transcription error: {e}")
                    finally:
                        try:
                            os.unlink(wav_file)
                        except:
                            pass

                    half = len(audio_buffer) // 2
                    if half % 2 != 0:
                        half -= 1
                    audio_buffer = audio_buffer[half:]

            else:
                command_buffer += data
                if len(command_buffer) >= SAMPLERATE * 2 * RECORD_COMMAND_SEC:
                    wav_file = save_temp_wav(command_buffer)
                    try:
                        result = whisper_model.transcribe(
                            wav_file,
                            language="en",
                            fp16=False,
                            temperature=0.0
                        )
                        command_text = result['text'].strip()
                        print(f"[Command]: {command_text}")

                        if command_text:
                            response = ask_ai(command_text)
                            print(f"[Miss Minutes]: {response}")
                            speak(response)

                    except Exception as e:
                        print(f"Command error: {e}")
                    finally:
                        try:
                            os.unlink(wav_file)
                        except:
                            pass

                    listening_for_command = False
                    command_buffer = b""

if __name__ == "__main__":
    main()