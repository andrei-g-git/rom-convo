from transformers import AutoModelForCausalLM, AutoTokenizer
import ollama

class LlmManager:
    
    def load_model(self, model_path, cache_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir=cache_dir).to("cuda")#, device_map="cuda")


    def generate_ollama_client_response(self, prompt, model):
        result = ollama.generate(model, prompt)
        return result.response



    def generate_response_old(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_length=50, do_sample=True)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    def test_list_ollama_models(self):
        print("ollama models:    ",ollama.list())

        response = ollama.generate(prompt="zi-mi o gluma scurta")
        print("response:   ", response)
    