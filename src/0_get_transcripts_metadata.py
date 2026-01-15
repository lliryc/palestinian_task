import subprocess
import multiprocessing
from pytimeparse.timeparse import timeparse
import pandas as pd
import os
from pathlib import Path
import hashlib

# TODO if {dialect}_playlists_processed.txt and {dialect}_playlists_videos dont exist, create them
# RUN FROM palestinian_task/
parent_dir = Path.cwd()

DATA_PATH = parent_dir / "data"

def fetch_playlist_video_urls(playlist_url):
    """
    Step 1: Fetch the *list of video URLs* for a given playlist.
    Uses --flat-playlist so we only get references (fast).
    """
    command = [
        "yt-dlp",
        "--cookies-from-browser", "Firefox",
        "--flat-playlist",
        "--skip-download",
        "--print", "%(webpage_url)s",
        playlist_url
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    # Each line in stdout is a video URL
    urls = result.stdout.strip().split("\n")
    # Filter out any empty lines
    return [u for u in urls if u.strip()]

def fetch_video_metadata(video_url):
    """
    Step 2: For a given *video URL*, extract desired metadata
    (e.g., title, duration, webpage_url) without downloading.
    """
    command = [
        "yt-dlp",
        "--skip-download",
        "--print", "%(duration_string)s\t%(upload_date)s",
        video_url
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout.strip()

def get_transcripts_metadata(dialect):
    script_directory = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(script_directory, f"{DATA_PATH}/{dialect}_playlists.txt"), "r") as playlist_file:
        playlist_urls = playlist_file.readlines()
        
    playlist_urls = [url.strip() for url in playlist_urls if url.strip()]
    
    playlist_urls = [url for url in set(playlist_urls)]
  
    with open(os.path.join(script_directory, f"{DATA_PATH}/{dialect}_playlists_processed.txt"), "r") as processed_file:
        processed = processed_file.readlines()
        
    processed = set([url.strip() for url in processed if url.strip()])
    
    playlist_urls = [url for url in playlist_urls if url not in processed]

    with open(os.path.join(script_directory, f"{DATA_PATH}/{dialect}_playlists_processed.txt"), "a") as processed_file:
      
        playlists_len = len(playlist_urls)
        
        if playlists_len  > 500:
          playlist_urls = playlist_urls[:500]
          playlists_len = 500
        
        for i, playlist_url in enumerate(playlist_urls):
            channel_id = (hashlib.md5(playlist_url.encode('utf-8'))).hexdigest()
            print(f"Processing playlist: {playlist_url} (#{i} from {playlists_len})")
            
            try:
        
              # --- Step 1: Fetch all video URLs from the playlist
              video_urls = fetch_playlist_video_urls(playlist_url)
              print(f"Found {len(video_urls)} video URLs in playlist.\n")

              # --- Step 2: Use multiprocessing to fetch metadata for each video
              # Create a Pool with 16 workers
              with multiprocessing.Pool(processes=16) as pool:
                  results = pool.map(fetch_video_metadata, video_urls)
              
              results = [result.split("\t") for result in results]
              # Add video URLs to the results
              results = [(video_url, *result) for video_url, result in zip(video_urls, results)]
              dialect_playlist_df = pd.DataFrame(results, columns=["video_url", "duration", "upload_date"])
              dialect_playlist_df["playlist_url"] = playlist_url
              dialect_playlist_df["duration_in_sec"] = dialect_playlist_df["duration"].apply(lambda x: timeparse(x))
              
              dialect_playlist_df.drop(columns=["duration"], inplace=True)
              
              dialect_playlist_df.to_csv(os.path.join(script_directory, f"{DATA_PATH}/{dialect}_playlists_videos", f"{channel_id}.csv"), index=False)
              # Print each metadata line (duration, upload_date)
              for line in results:
                  print(line)
              processed_file.write(f"{playlist_url}\n")
              processed_file.flush()
              
            except Exception as e:
                print(f"Error processing playlist {playlist_url}: {e}")
                continue

if __name__ == "__main__":
    get_transcripts_metadata("palestinian")
