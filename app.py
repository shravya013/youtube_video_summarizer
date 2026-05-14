import gradio as gr
from summarizer import VideoSummarizer
from rich.console import Console

console = Console()
summarizer = VideoSummarizer()

def process(url, model_choice):
    console.print(f"[green]Processing: {url}[/]")
    result = summarizer.process_video(url, model_size=model_choice)
    
    if result["status"] == "success":
        return (
            result["summary"],
            f"✅ Done! Files saved in `summaries/` folder\n\n"
            f"**Title:** {result['title']}\n"
            f"**Language:** {result['language']}\n"
            f"**Summary saved:** {result['summary_path']}"
        )
    else:
        return (f"Error: {result['message']}", "Failed")

# Gradio Interface
with gr.Blocks(title="YouTube Video Summarizer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎥 YouTube Video Summarizer\nUsing **faster-whisper** (local & free)")
    
    with gr.Row():
        url_input = gr.Textbox(label="YouTube URL", placeholder="https://youtube.com/watch?v=...")
        model_dropdown = gr.Dropdown(
            choices=["tiny", "base", "small", "medium"],
            value="small",
            label="Whisper Model (small = good balance)"
        )
    
    btn = gr.Button("Summarize Video", variant="primary")
    
    summary_output = gr.Markdown(label="Summary")
    status_output = gr.Textbox(label="Status", interactive=False)
    
    btn.click(
        process,
        inputs=[url_input, model_dropdown],
        outputs=[summary_output, status_output]
    )

    gr.Markdown("### Tips:\n- First run will download the model (~500MB-2GB)\n- Use `small` model for best speed/quality on laptop")

if __name__ == "__main__":
    demo.launch(share=False)   # Set share=True to get public link