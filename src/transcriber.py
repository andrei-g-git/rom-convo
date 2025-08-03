from transformers import WhisperProcessor, WhisperForConditionalGeneration
from torch import no_grad
import sounddevice as sd
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self):
        pass


    #old, w/ transformer whisper
    def load_model_and_processor(self, model_path, processor_path, cache_dir):
        self.model = WhisperForConditionalGeneration \
        .from_pretrained(model_path, cache_dir=cache_dir) \
        .to("cuda")

        self.processor = WhisperProcessor.from_pretrained(processor_path, cache_dir=cache_dir)
        print("attributes:     ", self.processor.attributes)

    def load_model(self, model_path, device="cuda"):
        self.model = WhisperModel(model_path)

    def transcribe_chunk(self, file_path):
        segments, info = self.model.transcribe(file_path, beam_size=7)
        transcription = ''.join(segment.text for segment in segments)
        return transcription


    #old, w/ transformer whisper
    def transcribe_audio(self, audio_data):
        audio = self.processor(
            audio_data,
            sampling_rate=self.sample_rate,
            return_tensors="pt"
        ) \
            .input_features \
            .to("cuda")

        print("audio tensor:   ",   audio)
        with no_grad():
            predicted_ids = self.model.generate(audio)

        transcriptions = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
        return transcriptions[0]
    
    #functionality is in separate recorder class now
    def listen_for_audio(
            self, 
            sample_rate=16000,
            duration=5
    ):
        self.sample_rate = sample_rate
        audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
        sd.wait()
        return audio_data.flatten()