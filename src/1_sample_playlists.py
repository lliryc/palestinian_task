"""
Sampling transcripts

Usage:
    1_sample_playlists (-i <input_file_path> | --input=<input_file_path>)
        (-o <output_path> | --output=<output_path>)
        (-d <dialect> | --dialect=<dialect>)
        [-s <n> | --sample_size=<n>]
        [-p <n> | --samples_per_playlist=<n>]
        [-t <sec> | --cutoff_duration=<sec>]
        [-y <yyyymmdd> | --cutoff_date=<yyyymmdd>]
    1_sample_playlists (-h | --help)

Options:
    -i <input_file_path> --input=<input_file_path>  Folder containing csv playlists (eg. palestinian_playlists_videos/)
    -o <output_path> --output=<output_path>         Path to write processed playlists (eg. palestinian_playlists_processed.txt) and videos folder (eg. palestinian_videos)
    -d <dialect> --dialect=<dialect>                Dialect being processed
    -s <n> --sample_size=<n>                        Number of samples to obtain [default: 150]
    -t <sec> --cutoff_duration=<sec>                Minimum duration in seconds [default: 360]
    -y <yyyymmdd> --cutoff_date=<yyyymmdd>          Cutoff date in YYYYMMDD format [default: 20250701]
    -h --help                                       Show this screen.

"""
import os
from pathlib import Path

import pandas as pd

from docopt import docopt

arguments = docopt(__doc__)


# TODO if {dialect}_playlists_processed.txt and {dialect}_playlists_videos dont exist, create them
# RUN FROM palestinian_task/
parent_dir = Path.cwd()

DATA_PATH = parent_dir / "data"


def presample_videos(df_playlists, sample_size, sample_per_playlist, random_state=42):
    total_size = sum(df.shape[0] for df in df_playlists)

    all_vids = pd.concat(df_playlists)

    samples = [df.sample(int(sample_size * df.shape[0] / total_size), random_state=random_state) for df in df_playlists]

    # samples = []
    # for df in df_playlists:
    #     df.sample(int(sample_size * df.shape[0] / total_size), random_state=random_state) for df in df_playlists if df.shape[0] >= sample_per_playlist else df]
    #     samples.append() = 
        
    cdf = pd.concat(samples)    
    import pdb; pdb.set_trace()
    return cdf

def get_cutoff_date(cutoff_date):
    # default is july 1st 2025
    return pd.to_datetime(f'{cutoff_date}', format="%Y%m%d")

def read_playlist_data(input_playlists_folder):
    df_playlists = []
    for file in os.listdir(input_playlists_folder):
        df = pd.read_csv(f"{input_playlists_folder}/{file}")
        df_playlists.append(df)
    return df_playlists

def filter_playlists(df_playlists, cutoff_date, cutoff_duration):
    # TODO: there should be a way to do this inplace
    filtered_playlists = []
    for df in df_playlists:
        # Step 1: Filter out rows where duration_in_sec or upload_date is missing
        df = df.dropna(subset=['upload_date', 'duration_in_sec']).reset_index(drop=True)
        
        # Convert upload_date to datetime
        try:
            df['upload_date'] = pd.to_datetime(df.upload_date.astype(int).astype(str), format="%Y%m%d")
        except:
            import pdb; pdb.set_trace()

        # Step 2: Filter out videos with duration less than cutoff duration and upload_date earlier than cutoff date
        df = (df[(df['upload_date'] >= cutoff_date) & (df['duration_in_sec'] >= cutoff_duration)]).reset_index(drop=True)
        
        # Step 3: remove duplicate videos
        df.drop_duplicates(subset=['video_url'], inplace=True)
        
        if not df.empty:
            filtered_playlists.append(df)
    
    return filtered_playlists

def main():
    input_file_path = arguments["--input"]
    output_path = arguments["--output"]

    sample_size = int(arguments['--sample_size'])
    samples_per_playlist = int(arguments['--samples_per_playlist'])
    cutoff_date = get_cutoff_date(arguments['--cutoff_date'])
    cutoff_duration = int(arguments['--cutoff_duration'])
    dialect = arguments['--dialect']



    df_playlists = read_playlist_data(input_file_path)

    df_playlists = filter_playlists(df_playlists, cutoff_date, cutoff_duration)

    cdf = presample_videos(df_playlists, sample_size, samples_per_playlist)
    import pdb; pdb.set_trace()
    cdf.to_csv(f"{output_path}/{dialect}_playlists_videos_presampled.csv", index=False)

if __name__ == "__main__":
    main()