from transformers import VitsModel, AutoTokenizer, AutoModelForTextToWaveform
from torch import no_grad
import scipy
import torchaudio

class Synthetizer:

    def load_model(self, model_path):
        self.model = VitsModel.from_pretrained(model_path)
        #self.model = AutoModelForTextToWaveform.from_pretrained(model_path)
        self.tokenizer =AutoTokenizer.from_pretrained(model_path)

    def synthetize_speech(self, text, audio_file_path):
        inputs = self.tokenizer(text, return_tensors="pt")
        with no_grad():
            output = self.model(**inputs).waveform
            output_np = output.cpu().float().numpy().T
            scipy.io.wavfile.write(audio_file_path, rate=self.model.config.sampling_rate, data=output_np)

    def synthetize_speech_NAH(self, text):
        inputs = self.tokenizer(text, return_tensors="pt")
        with no_grad():
            speech = self.model.generate(**inputs)
        return speech
    
    def save_audio(self, audio, file_path):
        torchaudio.save(file_path, audio, sample_rate=16000)


