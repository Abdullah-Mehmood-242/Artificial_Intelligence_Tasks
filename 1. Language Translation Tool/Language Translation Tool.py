import gradio as gr
from deep_translator import GoogleTranslator
from gtts import gTTS

print("Initializing AI Translation Interface...")

# Dynamically fetch all supported languages from the Google API
langs_dict = GoogleTranslator().get_supported_languages(as_dict=True)
lang_names = list(langs_dict.keys())

def translate_and_speak(text, src_lang, tg_lang):
    if not text.strip():
        return "Please enter text to translate.", None
    
    try:
        # 1. Process Translation
        translated_text = GoogleTranslator(
            source=langs_dict[src_lang], 
            target=langs_dict[tg_lang]
        ).translate(text)
        
        # 2. Process Text-to-Speech (TTS)
        lang_code = langs_dict[tg_lang][:2] 
        tts = gTTS(text=translated_text, lang=lang_code, slow=False)
        
        audio_path = "translated_audio.mp3"
        tts.save(audio_path)
        
        return translated_text, audio_path
        
    except Exception as e:
        return f"API Error Encountered: {str(e)}", None

# Build the Web User Interface (theme removed for Gradio 6.0)
with gr.Blocks() as app:
    gr.Markdown("# 🌐 AI Language Translation & Audio Tool")
    gr.Markdown("Built using Deep Translator (Google API) and gTTS.")
    
    with gr.Row():
        # Left Column: Input
        with gr.Column():
            source_lang = gr.Dropdown(choices=lang_names, value="english", label="Source Language")
            input_text = gr.Textbox(lines=6, placeholder="Enter text here...", label="Input Text")
            translate_btn = gr.Button("Translate", variant="primary")
            
        # Right Column: Output
        with gr.Column():
            target_lang = gr.Dropdown(choices=lang_names, value="spanish", label="Target Language")
            # show_copy_button removed to prevent TypeError; interactive=False ensures it acts as an output display
            output_text = gr.Textbox(lines=6, label="Translated Text", interactive=False)
            output_audio = gr.Audio(label="Pronunciation (TTS)", type="filepath")

    # Wire the button to the Python function
    translate_btn.click(
        fn=translate_and_speak,
        inputs=[input_text, source_lang, target_lang],
        outputs=[output_text, output_audio]
    )

if __name__ == "__main__":
    # Theme parameter moved to launch() to satisfy Gradio 6.0 requirements
    app.launch(theme=gr.themes.Base())