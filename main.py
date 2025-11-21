import torch
import nltk
import os
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- Setup NLTK ---
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
    nltk.download('punkt')

class LocalParaphraser:
    def __init__(self):
        print("--- Initializing 'ChatGPT-Style' Model ---")
        self.model_name = 'humarin/chatgpt_paraphraser_on_T5_base'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"Loading Model on {self.device.upper()}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        print("✅ Model Loaded.")

    def paraphrase_sentence(self, text):
        prompt = f"paraphrase: {text}"
        
        input_ids = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding="longest", 
            truncation=True, 
            max_length=128
        ).input_ids.to(self.device)

        outputs = self.model.generate(
            input_ids,
            max_length=128,
            num_beams=5,
            num_return_sequences=1, 
            no_repeat_ngram_size=2,
            temperature=1.5,
            top_k=50,
            top_p=0.95,
            do_sample=True
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def process_unlimited_text(self, full_text):
        if not full_text.strip():
            return ""
            
        sentences = nltk.sent_tokenize(full_text)
        final_result = []
        
        print(f"\nProcessing {len(sentences)} sentences...")
        print("-" * 40)
        
        for i, sentence in enumerate(sentences):
            para = self.paraphrase_sentence(sentence)
            final_result.append(para)
            # Optional: Print a dot for every sentence to show it's alive without spamming text
            print(f"Sentence {i+1} Done.")
            
        return " ".join(final_result)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    FILE_NAME = "input.txt"
    
    if not os.path.exists(FILE_NAME):
        print(f"❌ Error: Could not find '{FILE_NAME}'. Please create it first.")
    else:
        bot = LocalParaphraser()
        
        print(f"Reading from {FILE_NAME}...")
        with open(FILE_NAME, "r", encoding="utf-8") as f:
            original_text = f.read()
            
        result = bot.process_unlimited_text(original_text)
        
        if result:
            # Generate Timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            with open(FILE_NAME, "a", encoding="utf-8") as f:
                separator = (
                    f"\n\n{'='*40}\n"
                    f"PARAPHRASED OUTPUT - {timestamp}\n"
                    f"{'='*40}\n"
                )
                f.write(separator + result)
            
            print(f"\n✅ Done! Result appended to {FILE_NAME} at {timestamp}")
        else:
            print("\n⚠️ File was empty, nothing to paraphrase.")