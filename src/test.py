from recorder import Recorder
from transcriber import Transcriber
import pyaudio
import os

def main():
    stream  = pyaudio.PyAudio().open(
        format=pyaudio.paInt16, 
        channels=1,
        rate=16000,
        input=True,
        frames_per_buffer=1024
    )
    accumulated_transcription = ""
    recorder = Recorder()
    transcriber = Transcriber()
    transcriber.load_model("Artanis1551/whisper_romanian3")

    try:
        while True:
            chunk_file = "temp_chunk.wav"
            recorder.record_chunk(stream, chunk_file)
            transcription = transcriber.transcribe_chunk(chunk_file)
            print("TRANSCRIPTION:   \n", transcription)
            os.remove(chunk_file)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        stream.stop_stream()
        stream.close()
        pyaudio.PyAudio().terminate()

if __name__ == "__main__":
    main() 

    
