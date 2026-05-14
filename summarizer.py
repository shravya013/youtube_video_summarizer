import os
from pathlib import Path
from datetime import datetime
from faster_whisper import WhisperModel
from yt_dlp import YoutubeDL
from rich.console import Console

console = Console()

class VideoSummarizer:
    def __init__(self, model_size="base"):   # Changed default to "base"
        self.model_size = model_size
        self.model = None
        self.output_dir = Path("summaries")
        self.output_dir.mkdir(exist_ok=True)

    def load_model(self):
        if self.model is None:
            console.print(f"[cyan]Loading {self.model_size} model...[/]")
            console.print("[yellow]This may take a few minutes on first run...[/]")
            
            self.model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8"
            )
            console.print("[green]Model loaded successfully![/]")
        return self.model

    # Rest of the code remains same...
    def download_audio(self, url: str) -> str:
        console.print("[yellow]Downloading audio from YouTube...[/]")
        output_path = self.output_dir / "temp_audio"
        output_path.mkdir(exist_ok=True)

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': str(output_path / '%(title)s.%(ext)s'),
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'mp3'}],
            'quiet': True,
        }

        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            return str(Path(filename).with_suffix('.mp3'))

    def transcribe(self, audio_path: str):
        console.print("[yellow]Starting transcription... (this takes time on CPU)[/]")
        model = self.load_model()
        
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True
        )

        transcript = []
        full_text = ""
        for segment in segments:
            transcript.append({
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip()
            })
            full_text += segment.text.strip() + " "

        return full_text.strip(), transcript, info.language

    def summarize(self, text: str) -> str:
        summary = f"# Video Summary\n\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        summary += "## TL;DR\n" + text[:300] + "...\n\n"
        summary += "## Key Points\n"
        sentences = text.split('. ')
        for i, sent in enumerate(sentences[:12], 1):
            if len(sent) > 15:
                summary += f"- {sent.strip()}.\n"
        return summary

    def process_video(self, url: str, model_size="base"):
        try:
            audio_path = self.download_audio(url)
            full_text, segments, language = self.transcribe(audio_path)
            summary = self.summarize(full_text)

            title = Path(audio_path).stem
            ts = datetime.now().strftime("%Y%m%d_%H%M")
            base_name = f"{title[:50]}_{ts}"

            summary_path = self.output_dir / f"{base_name}_SUMMARY.md"
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(summary)

            # Cleanup
            if os.path.exists(audio_path):
                os.remove(audio_path)

            return {
                "status": "success",
                "title": title,
                "summary": summary,
                "summary_path": str(summary_path),
                "language": language
            }
        except Exception as e:
            console.print(f"[red]Error: {e}[/]")
            return {"status": "error", "message": str(e)}