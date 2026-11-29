from pathlib import Path

import kagglehub
from dotenv import load_dotenv

# Load KAGGLE_API_TOKEN from the .env file in the project root
load_dotenv(Path(__file__).resolve().parent.parent / '.env')

# Folder next to this script: data/an2dl2627
# (a subfolder, because kagglehub empties output_dir if force_download=True)
output_dir = Path(__file__).resolve().parent / 'an2dl2627'

# Download latest version
path = kagglehub.competition_download('an2dl2627', output_dir=str(output_dir))

print("Path to competition files:", path)