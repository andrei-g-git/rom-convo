import wave
import pyaudio

class Recorder:

    def record_chunk(self, stream, file_path, chunk_length=1, bitrate=16000, frames_per_buffer=1024):
        frames=[]
        for _ in range(0, int(bitrate / frames_per_buffer * chunk_length)):
            data = stream.read(frames_per_buffer)
            frames.append(data)
        wf = wave.open(file_path, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(pyaudio.PyAudio().get_sample_size(pyaudio.paInt16))
        wf.setframerate(bitrate)
        wf.writeframes(b''.join(frames))
        wf.close()
        