import boto3
from botocore import UNSIGNED
from botocore.config import Config
import os

# Configuration
BUCKET_NAME = 'natural-scenes-dataset'
SUBJ = 'subj01'
BASE_DEST = './nsd_data'

# Specific paths we discussed
PATHS_TO_DOWNLOAD = [
    # 1. Stimuli (The images) - ~40GB
    'nsddata_stimuli/stimuli/nsd/',
    
    # 2. Metadata & ROIs (Essential for interpretation) - ~49GB
    f'nsddata/ppdata/{SUBJ}/',
    f'nsddata/freesurfer/{SUBJ}/label/',
    
    # 3. Betas (The fsaverage b3 version) - Smallest high-quality brain slice
    f'nsddata_betas/ppdata/{SUBJ}/fsaverage/betas_fithrf_GLMdenoise_RR/'
]

s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))

def download_s3_folder(prefix, local_dir):
    paginator = s3.get_paginator('list_objects_v2')
    for result in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        print(result)
        if 'Contents' not in result: continue
        for obj in result['Contents']:
            key = obj['Key']
            # Create local path
            local_file_path = os.path.join(local_dir, key)
            if not os.path.exists(os.path.dirname(local_file_path)):
                os.makedirs(os.path.dirname(local_file_path))
            
            # Download file
            print(f"Downloading: {key}")
            s3.download_file(BUCKET_NAME, key, local_file_path)

if __name__ == "__main__":
    for path in PATHS_TO_DOWNLOAD:
        print(f"--- Starting Download: {path} ---")
        download_s3_folder(path, BASE_DEST)
    print("Download Complete!")
