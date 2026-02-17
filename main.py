#!/usr/bin/env python3
"""
BoK - Bump of Knowledge: Viral Clip Generator

Main entry point for the pipeline.
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional

from src.downloader import Downloader
from src.transcriber import Transcriber
from src.alpha_finder import AlphaFinder
from src.clipper import Clipper
from src.utils import ensure_dir, save_json, sanitize_filename


def create_summary(video_info: dict, transcript: dict, clips_result: dict, extracted_clips: list) -> str:
    """Generate a markdown summary of the processing."""
    lines = [
        f"# BoK Processing Summary",
        f"",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Source Video",
        f"",
        f"- **Title**: {video_info.get('title', 'Unknown')}",
        f"- **Channel**: {video_info.get('channel', 'Unknown')}",
        f"- **Duration**: {video_info.get('duration', 0) // 60}m {video_info.get('duration', 0) % 60}s",
        f"",
        f"## Transcript",
        f"",
        f"- **Language**: {transcript.get('language', 'Unknown')}",
        f"- **Segments**: {len(transcript.get('segments', []))}",
        f"",
        f"## Clips Found",
        f"",
        f"**Analysis Notes**: {clips_result.get('analysis_notes', 'N/A')}",
        f"",
    ]

    for clip in extracted_clips:
        status = "✓" if 'output_path' in clip and 'error' not in clip else "✗"
        lines.extend([
            f"### Clip {clip['clip_number']} {status}",
            f"",
            f"- **Time**: {clip['start_time']} → {clip['end_time']} ({clip['duration']:.1f}s)",
            f"- **Virality Score**: {clip['virality_score']}/10",
            f"- **Tags**: {', '.join(clip.get('tags', []))}",
            f"",
            f"**Hook**: {clip['hook']}",
            f"",
            f"**Why it's viral**: {clip['summary']}",
            f"",
        ])
        if 'output_path' in clip:
            lines.append(f"**Output**: `{clip['output_path']}`")
        if 'error' in clip:
            lines.append(f"**Error**: {clip['error']}")
        lines.append("")

    return "\n".join(lines)


def process_video(
    url: str,
    output_dir: str = "./output",
    downloads_dir: str = "./downloads",
    whisper_model: str = "base",
    llm_model: str = "gpt-4o",
    vertical: bool = True,
    max_clips: int = 5,
    add_captions: bool = True,
    clip_workers: int | None = None,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
) -> dict:
    """
    Process a video through the full pipeline.

    Args:
        url: YouTube video URL
        output_dir: Directory for output clips
        downloads_dir: Directory for downloaded videos
        whisper_model: Whisper model size
        llm_model: OpenAI model for analysis
        vertical: Crop clips to vertical format
        max_clips: Maximum clips to extract
        clip_workers: Optional worker count for parallel clip extraction

    Returns:
        dict with all processing results
    """
    print("=" * 60)
    print("BoK - Bump of Knowledge: Viral Clip Generator")
    print("=" * 60)

    def emit_progress(step: str, progress: int, message: str) -> None:
        if progress_callback:
            progress_callback(step, progress, message)

    emit_progress("starting", 1, "Initializing run")

    # Step 1: Download
    emit_progress("download", 5, "Downloading source video")
    print("\n📥 Step 1: Downloading video...")
    downloader = Downloader(downloads_dir)
    video_info = downloader.download(url)
    print(f"   Downloaded: {video_info['title']}")
    emit_progress("download", 20, f"Downloaded: {video_info['title']}")

    # Step 2: Prepare Output Directory
    emit_progress("prepare", 25, "Preparing workspace")
    print("\n📁 Step 2: Preparing workspace...")
    video_name = sanitize_filename(video_info['title'])
    output_video_dir = Path(output_dir) / video_name
    ensure_dir(output_video_dir)
    transcript_path = output_video_dir / "transcript.json"

    # Step 3: Transcribe
    emit_progress("transcribe", 30, "Transcribing audio")
    print("\n📝 Step 3: Transcribing...")
    if transcript_path.exists():
        print(f"   Found existing transcript: {transcript_path}")
        from src.utils import load_json
        transcript = load_json(transcript_path)
        emit_progress("transcribe", 55, "Loaded existing transcript")
    else:
        transcriber = Transcriber(whisper_model)
        transcript = transcriber.transcribe(video_info['path'])
        save_json(transcript, transcript_path)
        print(f"   Transcribed {len(transcript['segments'])} segments")
        emit_progress("transcribe", 55, f"Transcribed {len(transcript['segments'])} segments")

    # Step 4: Find Alpha
    emit_progress("analyze", 60, "Analyzing transcript for viral clips")
    print("\n🔍 Step 4: Finding viral clips...")
    finder = AlphaFinder(model=llm_model)
    clips_result = finder.find_clips(transcript, max_clips=max_clips)
    print(f"   Found {len(clips_result['clips'])} clips")
    emit_progress("analyze", 75, f"Found {len(clips_result['clips'])} candidate clips")

    # Step 5: Extract Clips
    emit_progress("extract", 80, "Extracting clips")
    print("\n✂️  Step 5: Extracting clips...")
    clipper = Clipper(output_dir)
    extracted_clips = clipper.extract_clips_from_analysis(
        video_path=video_info['path'],
        clips_data=clips_result,
        video_name=video_name,
        vertical=vertical,
        transcript=transcript,
        add_captions=add_captions,
        max_workers=clip_workers,
    )
    successful_clips = len([c for c in extracted_clips if 'error' not in c])
    emit_progress("extract", 95, f"Extracted {successful_clips} clips")

    # Step 6: Generate Summary
    emit_progress("finalize", 98, "Writing manifest and summary")
    print("\n📄 Step 6: Generating summary...")
    
    # Save manifest
    manifest = {
        'video_info': video_info,
        'transcript_segments': len(transcript['segments']),
        'clips': extracted_clips,
        'analysis_notes': clips_result.get('analysis_notes', ''),
        'processed_at': datetime.now().isoformat(),
    }
    save_json(manifest, output_video_dir / "manifest.json")

    # Save summary
    summary_md = create_summary(video_info, transcript, clips_result, extracted_clips)
    (output_video_dir / "summary.md").write_text(summary_md)

    print("\n" + "=" * 60)
    print("✅ Processing complete!")
    print(f"   Output: {output_video_dir}")
    print(f"   Clips: {len([c for c in extracted_clips if 'error' not in c])}")
    print("=" * 60)
    emit_progress("complete", 100, "Run completed")

    return {
        'video_info': video_info,
        'transcript': transcript,
        'clips_result': clips_result,
        'extracted_clips': extracted_clips,
        'output_dir': str(output_video_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="BoK - Bump of Knowledge: Extract viral clips from videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "https://youtube.com/watch?v=..."
  python main.py "https://youtube.com/watch?v=..." --max-clips 3
  python main.py --batch urls.txt
        """,
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube video URL to process",
    )
    parser.add_argument(
        "--batch",
        "-b",
        metavar="FILE",
        help="Process multiple URLs from a text file",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="./output",
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--downloads",
        "-d",
        default="./downloads",
        help="Downloads directory (default: ./downloads)",
    )
    parser.add_argument(
        "--whisper-model",
        "-w",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--llm-model",
        "-l",
        default="gpt-5.2",
        help="OpenAI model for analysis (default: gpt-5.2)",
    )
    parser.add_argument(
        "--max-clips",
        "-m",
        type=int,
        default=5,
        help="Maximum clips to extract (default: 5)",
    )
    parser.add_argument(
        "--no-vertical",
        action="store_true",
        help="Don't crop to vertical 9:16 format",
    )
    parser.add_argument(
        "--no-caption",
        action="store_true",
        help="Don't add TikTok-style captions to clips",
    )
    parser.add_argument(
        "--clip-workers",
        type=int,
        default=None,
        help="Clip extraction workers (default: auto)",
    )

    args = parser.parse_args()

    # Handle batch mode
    if args.batch:
        batch_file = Path(args.batch)
        if not batch_file.exists():
            print(f"Error: Batch file not found: {args.batch}")
            sys.exit(1)

        urls = [line.strip() for line in batch_file.read_text().splitlines() if line.strip() and not line.startswith('#')]
        print(f"Processing {len(urls)} videos...")

        for i, url in enumerate(urls, 1):
            print(f"\n{'='*60}")
            print(f"Processing video {i}/{len(urls)}")
            try:
                process_video(
                    url=url,
                    output_dir=args.output,
                    downloads_dir=args.downloads,
                    whisper_model=args.whisper_model,
                    llm_model=args.llm_model,
                    vertical=not args.no_vertical,
                    max_clips=args.max_clips,
                    add_captions=not args.no_caption,
                    clip_workers=args.clip_workers,
                )
            except Exception as e:
                print(f"Error processing {url}: {e}")
                continue

    elif args.url:
        process_video(
            url=args.url,
            output_dir=args.output,
            downloads_dir=args.downloads,
            whisper_model=args.whisper_model,
            llm_model=args.llm_model,
            vertical=not args.no_vertical,
            max_clips=args.max_clips,
            add_captions=not args.no_caption,
            clip_workers=args.clip_workers,
        )

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
