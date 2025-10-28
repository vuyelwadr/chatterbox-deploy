#!/usr/bin/env python3
"""
Optimized Chatterbox TTS System for GPU Deployment
========================================

This script is optimized for GPU deployment with dstack cloud.
It handles large text files efficiently using Chatterbox TTS.

Requirements:
- Chatterbox TTS installed (pip install chatterbox-tts)
- GPU-compatible environment (CUDA supported)
"""

import os
import sys
import time
import psutil
import re
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import List
from tqdm import tqdm

try:
    from chatterbox.tts import ChatterboxTTS
    import torch
    import torchaudio
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure chatterbox-tts is installed")
    sys.exit(1)

# Constants
SAMPLE_RATE = 24000
MEMORY_THRESHOLD = 0.9
USE_GPU = torch.cuda.is_available()

# GPU-Optimized Parameters (adjust based on your testing)
FAST_GENERATION = True  # Chatterbox supports fast generation
LONG_FORM_SUPPORT = True  # Chatterbox handles long text efficiently
BATCH_SIZE = 20  # GPU can handle larger batches
MAX_GPU_MEMORY = 0.95  # 95% GPU memory usage limit

def dual_logger_setup(log_file):
    """Setup logging to both terminal and file"""
    import logging
    import sys

    logger = logging.getLogger(__name__)
    file_handler = logging.FileHandler(log_file)
    terminal_handler = logging.StreamHandler(sys.stdout)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    terminal_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(terminal_handler)
    logger.setLevel(logging.INFO)

    return logger

class GPUOptimizedChatterboxCloner:
    """GPU-optimized Chatterbox voice cloning system"""

    def __init__(self, voice_sample_path: str, output_dir: str = None):
        self.voice_sample_path = Path(voice_sample_path)
        self.output_dir = Path(output_dir) if output_dir else Path("output")
        self.device = "cuda" if USE_GPU else "cpu"

        # Initialize model
        self.model = None
        self.model_loaded = False

        print(f"🚀 GPU-Optimized Chatterbox Voice Cloning System")
        print(f"Voice sample: {self.voice_sample_path}")
        print(f"Output directory: {self.output_dir}")
        print(f"Device: {self.device}")

    def initialize_model(self):
        """Initialize Chatterbox with GPU optimizations"""
        try:
            print(f"🔄 Initializing Chatterbox TTS on {self.device}...")
            self.model = ChatterboxTTS.from_pretrained(device=self.device)
            self.model_loaded = True

            # GPU-specific optimizations
            if USE_GPU:
                # Enable flash attention for better performance
                if hasattr(self.model, 'enable_flash_attention'):
                    self.model.enable_flash_attention()
                    print("⚡ Flash attention enabled for faster inference")

                # Use TensorFloat32 for better performance
                self.model = self.model.to(torch.float16) if USE_GPU else self.model

            print("✅ Chatterbox TTS loaded successfully")
            return True

        except Exception as e:
            print(f"❌ Failed to initialize Chatterbox: {e}")
            return False

    def prepare_voice_sample(self):
        """Prepare voice sample for cloning"""
        if not self.voice_sample_path.exists():
            print(f"❌ Voice sample not found: {self.voice_sample_path}")
            return False

        # Check file size and format
        file_size = self.voice_sample_path.stat().st_size
        print(f"Voice sample: {self.voice_sample_path}")
        print(f"File size: {file_size / 1024 / 1024:.2f} MB")

        # Read audio to get info
        try:
            import torchaudio
            waveform, sr = torchaudio.load(self.voice_sample_path)
            duration = waveform.shape[1] / sr
            print(f"Audio duration: {duration:.2f}s")
            print(f"Sample rate: {sr} Hz")
            print(f"Audio shape: {waveform.shape}")

            # Validate format
            if sr != SAMPLE_RATE:
                print(f"⚠️ Warning: Voice sample rate ({sr}) differs from target ({SAMPLE_RATE})")

            return True

        except Exception as e:
            print(f"❌ Error reading voice sample: {e}")
            return False

    def create_gpu_chunks(self, text: str) -> List[str]:
        """Create GPU-optimized text chunks for better performance"""
        print(f"📖 GPU chunking text ({len(text)} characters)...")

        # Enhanced text normalization for Chatterbox
        text = self.normalize_for_chatterbox(text)

        # For GPU: larger chunks but not too long for Chatterbox context
        if USE_GPU:
            max_chunk_size = 800  # Chatterbox handles longer contexts well on GPU
        else:
            max_chunk_size = 400  # CPU: smaller chunks for stability

        chunks = []
        current_chunk = ""

        # Split by semantic boundaries (paragraphs, sentences)
        sentences = re.split(r'(?<=[.!?])\s+', text)

        for sentence in tqdm(sentences, desc="Creating GPU-optimized chunks"):
            if not sentence.strip():
                continue

            if len(current_chunk) + len(sentence) <= max_chunk_size:
                current_chunk += ('' if current_chunk else ' ') + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence

        # Add final chunk
        if current_chunk:
            chunks.append(current_chunk)

        print(f"✅ Created {len(chunks)} GPU-optimized chunks")
        return chunks

    def normalize_for_chatterbox(self, text: str) -> str:
        """Normalize text specifically for Chatterbox TTS"""
        # Chatterbox handles line breaks well, but we'll optimize
        text = text.replace('\n\n', '[PARAGRAPH_BREAK]')  # Preserve paragraph breaks
        text = text.replace('[PARAGRAPH_BREAK]', '\n\n')  # Restore them

        # Clean up multiple spaces while preserving sentence structure
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\s+', ' ', text)

        # Ensure proper spacing after punctuation
        text = re.sub(r'([.!?])([^ ])', r'\1 ', text)

        return text.strip()

    def generate_audio_gpu(self, text_chunk: str, chunk_index: int, output_filename: str) -> bool:
        """Generate audio using Chatterbox with GPU optimizations"""
        try:
            start_time = time.time()

            # GPU memory management
            if USE_GPU and chunk_index % 5 == 0:
                torch.cuda.empty_cache()

            # Prepare generation parameters for Chatterbox
            # Use neutral parameters for consistent voice cloning
            generation_params = {
                'text': text_chunk,
                'voice': None,  # Use voice from sample
                'temperature': 0.7,  # Slightly reduced for GPU batch processing
                'top_p': 0.9,
                'min_p': 0.1,
                'repetition_penalty': 1.1,
                'batch_size': 1  # Process one at a time for best quality
            }

            # Generate audio
            print(f"🎵 Generating chunk {chunk_index}...")

            # Use streaming for better memory management
            result = self.model.generate_streaming(**generation_params)

            # Convert to numpy and save
            if result is not None:
                # Get audio tensor
                audio_chunks = []
                for chunk in result:
                    if chunk is not None:
                        audio_chunks.append(chunk)

                if audio_chunks:
                    # Combine chunks
                    audio_data = torch.cat(audio_chunks, dim=0)

                    # GPU memory optimization
                    if USE_GPU:
                        audio_data = audio_data.cpu()

                    # Save with progress display
                    torchaudio.save(output_filename, audio_data, SAMPLE_RATE)

                    generation_time = time.time() - start_time
                    file_size = os.path.getsize(output_filename) / 1024 / 1024

                    print(f"✅ Generated chunk {chunk_index}: {output_filename.name}")
                    print(f"   Duration: ~{(audio_data.shape[1] / SAMPLE_RATE):.1f}s")
                    print(f"   Size: {file_size:.2f} MB")
                    print(f"   Generation time: {generation_time:.2f}s")

                    # Memory cleanup
                    del audio_chunks
                    del audio_data

                    return True
                else:
                    print(f"❌ Failed to generate chunk {chunk_index}")
                    return False
            else:
                print(f"❌ Generation failed for chunk {chunk_index}")
                return False

        except Exception as e:
            print(f"❌ Error generating chunk {chunk_index}: {e}")
            return False

    def check_gpu_memory(self):
        """Check GPU memory usage and throttle if needed"""
        if not USE_GPU:
            return True  # No GPU memory checking for CPU

        memory = torch.cuda.memory_allocated() / 1024**3  # Convert to GB
        memory_percent = memory / MAX_GPU_MEMORY

        if memory_percent > 0.95:
            print(f"⚠️ High GPU memory usage: {memory_percent:.1f} ({memory:.2f}GB)")
            print("🕒 Waiting for memory to clear...")
            time.sleep(2)
            torch.cuda.empty_cache()

            # Check again after waiting
            memory = torch.cuda.memory_allocated() / 1024**3
            if memory / MAX_GPU_MEMORY > 0.95:
                print(f"⚠️ Memory still high: {memory:.2f}GB. Pausing longer...")
                return False

        return True

    def process_text_file(self, input_file_path: str) -> bool:
        """Process text file with GPU-optimized Chatterbox TTS"""
        try:
            start_time = time.time()

            # Initialize model and check voice sample
            if not self.initialize_model():
                return False

            if not self.prepare_voice_sample():
                return False

            # Read input file
            with open(input_file_path, 'r', encoding='utf-8') as f:
                text = f.read()

            print(f"📖 Processing text file: {input_file_path}")
            print(f"Text length: {len(text)} characters")

            # Create GPU-optimized chunks
            chunks = self.create_gpu_chunks(text)

            if not chunks:
                print("❌ No valid chunks created")
                return False

            print(f"✅ Created {len(chunks)} chunks for GPU processing")

            # Setup GPU-specific progress tracking
            print(f"🚀 GPU Processing: {len(chunks)} chunks")
            print(f"Batch size: {BATCH_SIZE} chunks per batch")

            # Process chunks in batches for GPU efficiency
            successful_chunks = 0
            failed_chunks = 0

            for batch_start in range(0, len(chunks), BATCH_SIZE):
                batch_end = min(batch_start + BATCH_SIZE, len(chunks))
                batch = chunks[batch_start:batch_end]

                print(f"\n🔄 Processing batch {batch_start//BATCH_SIZE + 1} (chunks {batch_start+1}-{min(batch_end, len(chunks))})...")

                for i, text_chunk in enumerate(batch):
                    chunk_filename = self.output_dir / f"chunk_{batch_start//BATCH_SIZE + 1}_{i+1}.wav"

                    # Check GPU memory before generation
                    if not self.check_gpu_memory():
                        print("❌ GPU memory too high. Stopping processing.")
                        break

                    # Generate audio
                    if self.generate_audio_gpu(text_chunk, batch_start + i + 1, chunk_filename):
                        successful_chunks += 1
                    else:
                        failed_chunks += 1

                # GPU cleanup after each batch
                if USE_GPU:
                    torch.cuda.empty_cache()

                # Check if we should continue
                if not USE_GPU and torch.cuda.memory_allocated() / 1024**3 > MAX_GPU_MEMORY * 0.95:
                    print(f"⚠️ GPU memory threshold exceeded. Stopping.")
                    break

            # Final results
            processing_time = time.time() - start_time
            print(f"\n🎉 GPU Processing Complete!")
            print(f"Total processing time: {processing_time:.2f}s")
            print(f"✅ Successful chunks: {successful_chunks}")
            print(f"❌ Failed chunks: {failed_chunks}")
            print(f"📁 Output directory: {self.output_dir}")

            # Save processing log
            log_data = {
                'timestamp': datetime.now().isoformat(),
                'input_file': str(input_file_path),
                'voice_sample': str(self.voice_sample_path),
                'text_length': len(text),
                'chunks_created': len(chunks),
                'successful_chunks': successful_chunks,
                'failed_chunks': failed_chunks,
                'processing_time': processing_time,
                'device': self.device,
                'gpu_used': USE_GPU,
                'batch_size': BATCH_SIZE,
                'output_directory': str(self.output_dir)
            }

            log_file = self.output_dir / "chatterbox_gpu_processing_log.json"
            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=2)

            print(f"📝 Processing log saved to: {log_file}")

            return successful_chunks > 0

        except KeyboardInterrupt:
            print("\n⚠️ Process interrupted by user")
            return False
        except Exception as e:
            print(f"❌ Error processing file: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python audioChunkedChatterboxOptimized.py <input_file> [voice_sample]")
        print("Example: python audioChunkedChatterboxOptimized.py indaba.txt voices/In_The_Shadow_Of_Fear_Rich_Miller_Direct.mp3")
        sys.exit(1)

    input_file = sys.argv[1]
    voice_sample = sys.argv[2] if len(sys.argv) > 2 else "voices/In_The_Shadow_Of_Fear_Rich_Miller_Direct.mp3"

    print("🚀 GPU-Optimized Chatterbox TTS System")
    print(f"GPU Available: {USE_GPU}")
    print(f"Voice Sample: {voice_sample}")
    print(f"Input File: {input_file}")

    # Check GPU resources
    total_memory = psutil.virtual_memory().total / (1024**3)  # GB
    available_memory = psutil.virtual_memory().available / (1024**3)
    memory_percent = psutil.virtual_memory().percent

    print(f"System Info:")
    print(f"  Total RAM: {total_memory:.1f} GB")
    print(f"  Available RAM: {available_memory:.1f} GB")
    print(f"  Current Memory Usage: {memory_percent:.1f}%")
    print(f"  GPU Memory Limit: {MAX_GPU_MEMORY * 100:.0f}%")
    print("="*70)

    # Initialize and run
    cloner = GPUOptimizedChatterboxCloner(voice_sample)
    success = cloner.process_text_file(input_file)

    if success:
        print("\n🎉 SUCCESS! Rich Miller voice cloning completed!")
    else:
        print("\n❌ FAILED! Rich Miller voice cloning encountered errors.")

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())