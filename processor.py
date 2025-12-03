import cv2
import os
import whisper
import json
from moviepy import VideoFileClip

class VideoProcessor:
    def __init__(self,video_path,output_folder='processed_data'):
        self.video_path = video_path
        self.output_folder = output_folder
        self.frames_folder = os.path.join(output_folder,"frames")
        self.audio_path = os.path.join(output_folder,"audio.mp3")
        self.transcript_path = os.path.join(output_folder, "transcript.json")

        os.makedirs(self.frames_folder,exist_ok=True)

    def extract_frames(self,interval=2):
        print(f"📸 Starting frame extraction (every {interval} seconds)...")
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps * interval)

        count = 0
        saved_count = 0
        frames_metadata = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if count % frame_interval == 0:
                timestamp = count / fps
                frame_filename = f"frame_{saved_count:04d}.jpg"
                frame_full_path = os.path.join(self.frames_folder,frame_filename)

                cv2.imwrite(frame_full_path,frame)

                frames_metadata.append({
                    "image_path": frame_full_path,
                    "timestamp": timestamp,
                    "frame_id": saved_count
                })
                saved_count += 1

            count += 1

        cap.release()
        print(f"✅ {saved_count} frames saved to '{self.frames_folder}'.")
        return frames_metadata

    def extract_audio_and_transcript(self):
        print("🎤 Starting audio extraction and Transcript (Whisper) process...")

        try:
            video_clip = VideoFileClip(self.video_path)
            video_clip.audio.write_audiofile(self.audio_path,logger=None)
            video_clip.close()
        except Exception as e:
            print(f"Error: Could not create audio file. {e}")
            return None
        
        model = whisper.load_model("base")

        result = model.transcribe(self.audio_path)

        with open(self.transcript_path,"w",encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=4)

        print(f"Transcript saved to '{self.transcript_path}' file.")
        return result
    
    def run(self):
        self.extract_frames(interval=2)
        self.extract_audio_and_transcript()

if __name__ == "__main__":
    video_file = "videorag/denemevideosu.mp4" 
    
    if os.path.exists(video_file):
        processor = VideoProcessor(video_file)
        processor.run()
    else:
        print(f"❌ Error: '{video_file}' not found. Please add a video to the project folder.")