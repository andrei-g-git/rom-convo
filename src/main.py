from transcriber import Transcriber
from llm_manager import LlmManager
from synthetizer import Synthetizer
from recorder import Recorder
import torch

print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.current_device())


def main():
    # recorder = Recorder()
    # recorder.record_chunk()


    transcriber = Transcriber()
    llm_manager = LlmManager()
    synthetizer = Synthetizer() 
     #"Qwen/Qwen3-0.6B-GGUF"
    #llm_manager.load_model("Qwen/Qwen3-0.6B", "F:\model cache")     

    transcriber.load_model_and_processor("Artanis1551/whisper_romanian3", "Artanis1551/whisper_romanian3", "F:\model cache")
    synthetizer.load_model("facebook/mms-tts-ron")

    #while True:
    audio = transcriber.listen_for_audio(16000, 5)
    transcription = transcriber.transcribe_audio(audio)
    print("transcribed audio:   ", transcription)

    prompt = "/no_think " + transcription
    response = llm_manager.generate_ollama_client_response(prompt, "qwen3:0.6b") #"Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf:latest"

    response = response.replace("<think>", "") \
        .replace("</think>", "")
    
    print("GENERATED RESPONSE:   ", response)

    audio = synthetizer.synthetize_speech(response, "output_audio.wav")
    synthetizer.save_audio(audio, "torch_output_audio.wav")

     

if __name__ == "__main__":
    
    main() 