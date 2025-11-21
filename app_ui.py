import customtkinter as ctk
import threading
import torch
import nltk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- 1. THE BRAIN (Updated for Paragraphs) ---
class LocalParaphraser:
    def __init__(self, status_callback=None, progress_callback=None):
        self.status_callback = status_callback
        self.progress_callback = progress_callback
        self._update_status("Initializing T5 Model...")
        
        # Check for NLTK
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')
            nltk.download('punkt')

        self.model_name = 'humarin/chatgpt_paraphraser_on_T5_base'
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self._update_status(f"Loading Model on {self.device.upper()}... (Please wait)")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        self._update_status(f"✅ Ready on {self.device.upper()}")

    def _update_status(self, msg):
        if self.status_callback:
            self.status_callback(msg)
        print(msg)

    def paraphrase_sentence(self, text):
        prompt = f"paraphrase: {text}"
        input_ids = self.tokenizer(prompt, return_tensors="pt", padding="longest", truncation=True, max_length=128).input_ids.to(self.device)
        
        outputs = self.model.generate(
            input_ids, max_length=128, num_beams=5, num_return_sequences=1, 
            no_repeat_ngram_size=2, temperature=1.5, top_k=50, top_p=0.95, do_sample=True
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def process_text_preserving_paragraphs(self, full_text):
        if not full_text.strip(): return ""
        
        # Split by double newlines (paragraphs) or single lines depending on input
        # We split by lines to preserve exact formatting
        lines = full_text.split('\n')
        final_lines = []
        
        total_lines = len(lines)
        
        for i, line in enumerate(lines):
            # Update Progress Bar
            if self.progress_callback:
                self.progress_callback((i + 1) / total_lines)

            if not line.strip():
                # If it's an empty line (gap), keep it empty
                final_lines.append("")
                continue
            
            # If line has text, tokenize sentences inside that line
            sentences = nltk.sent_tokenize(line)
            para_results = []
            
            self._update_status(f"Processing paragraph {i+1}/{total_lines}...")
            
            for sentence in sentences:
                para_results.append(self.paraphrase_sentence(sentence))
            
            # Join sentences back into a paragraph
            final_lines.append(" ".join(para_results))
            
        self._update_status("✅ Done!")
        # Join lines back with original newline characters
        return "\n".join(final_lines)

# --- 2. THE MODERN UI ---
class ParaphraseApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Config
        self.title("NextQuill AI - Pro Edition")
        self.geometry("1100x700")
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        # Layout Configuration
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- TITLE BAR ---
        self.title_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.title_frame.grid(row=0, column=0, sticky="ew", padx=20, pady=(15, 0))
        
        self.logo_label = ctk.CTkLabel(self.title_frame, text="NextQuill AI", font=("Roboto Medium", 24))
        self.logo_label.pack(side="left")
        
        self.version_label = ctk.CTkLabel(self.title_frame, text="v2.0 • T5-Base", text_color="gray")
        self.version_label.pack(side="left", padx=10, pady=(5,0))

        # --- MAIN CONTENT AREA ---
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=10)
        self.content_frame.grid_columnconfigure(0, weight=1)
        self.content_frame.grid_columnconfigure(1, weight=1)
        self.content_frame.grid_rowconfigure(1, weight=1)

        # LEFT SIDE (Input)
        self.input_header = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.input_header.grid(row=0, column=0, sticky="ew", padx=5, pady=(0,5))
        
        ctk.CTkLabel(self.input_header, text="Original Text", font=("Arial", 14, "bold")).pack(side="left")
        ctk.CTkButton(self.input_header, text="Clear", width=60, height=24, fg_color="#444", hover_color="#666", command=self.clear_input).pack(side="right")

        self.input_box = ctk.CTkTextbox(self.content_frame, font=("Arial", 14), corner_radius=8)
        self.input_box.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        # RIGHT SIDE (Output)
        self.output_header = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.output_header.grid(row=0, column=1, sticky="ew", padx=5, pady=(0,5))
        
        ctk.CTkLabel(self.output_header, text="Paraphrased Result", font=("Arial", 14, "bold")).pack(side="left")
        ctk.CTkButton(self.output_header, text="Copy", width=60, height=24, fg_color="#2CC985", hover_color="#229965", text_color="white", command=self.copy_output).pack(side="right")

        self.output_box = ctk.CTkTextbox(self.content_frame, font=("Arial", 14), corner_radius=8, fg_color="#1a1a1a")
        self.output_box.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)

        # --- FOOTER / CONTROLS ---
        self.footer_frame = ctk.CTkFrame(self, fg_color="#2b2b2b", corner_radius=0)
        self.footer_frame.grid(row=2, column=0, sticky="ew")
        self.footer_frame.grid_columnconfigure(0, weight=1)

        # Progress Bar
        self.progress_bar = ctk.CTkProgressBar(self.footer_frame, height=10)
        self.progress_bar.grid(row=0, column=0, sticky="ew", padx=30, pady=(15, 5))
        self.progress_bar.set(0)

        # Status Label
        self.status_label = ctk.CTkLabel(self.footer_frame, text="System Ready", text_color="silver")
        self.status_label.grid(row=1, column=0, sticky="ew", pady=(0, 5))

        # Main Action Button
        self.action_button = ctk.CTkButton(self.footer_frame, text="Paraphrase Text", height=45, font=("Arial", 16, "bold"), command=self.start_paraphrase_thread)
        self.action_button.grid(row=2, column=0, sticky="ew", padx=30, pady=(5, 20))

        # --- Logic Initialization ---
        self.bot = None
        self.action_button.configure(state="disabled", text="Loading AI Model...")
        threading.Thread(target=self.load_model_background).start()

    # --- LOGIC HANDLERS ---
    def load_model_background(self):
        self.bot = LocalParaphraser(status_callback=self.update_status_safe, progress_callback=self.update_progress_safe)
        self.action_button.configure(state="normal", text="Paraphrase Text")

    def update_status_safe(self, message):
        self.status_label.configure(text=message)
    
    def update_progress_safe(self, value):
        self.progress_bar.set(value)

    def clear_input(self):
        self.input_box.delete("0.0", "end")
        self.status_label.configure(text="Input cleared.")

    def copy_output(self):
        text = self.output_box.get("0.0", "end")
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status_label.configure(text="✅ Copied to clipboard!")

    def start_paraphrase_thread(self):
        text = self.input_box.get("0.0", "end")
        if not text.strip():
            self.status_label.configure(text="⚠️ Input is empty!")
            return

        self.action_button.configure(state="disabled", text="Processing...")
        self.output_box.delete("0.0", "end")
        self.progress_bar.set(0)
        
        threading.Thread(target=self.run_logic, args=(text,)).start()

    def run_logic(self, text):
        try:
            # Calls the new Paragraph-Aware method
            result = self.bot.process_text_preserving_paragraphs(text)
            self.output_box.insert("0.0", result)
        except Exception as e:
            self.output_box.insert("0.0", f"Error: {str(e)}")
        finally:
            self.action_button.configure(state="normal", text="Paraphrase Text")
            self.progress_bar.set(1) # Set to 100% on finish

if __name__ == "__main__":
    app = ParaphraseApp()
    app.mainloop()