import pandas as pd
from pathlib import Path
import random

base_dir = Path('.')
images_dir = base_dir / 'data' / 'images'

rows = []
species_folders = [d for d in images_dir.iterdir() if d.is_dir()]

for label, species_folder in enumerate(species_folders):
    species_name = species_folder.name
    for img_path in species_folder.glob('*.*'):
        if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue

        rand_val = random.random()
        if rand_val < 0.8:
            split = 'train'
        elif rand_val < 0.9:
            split = 'val'
        else:
            split = 'test'

        rows.append({
            # Yahan humne path se 'data/' hata diya hai
            'path': str(img_path.relative_to(base_dir / 'data')), 
            'label': label,
            'obs_id': f'{species_name}_{img_path.stem}',
            'split': split
        })

df = pd.DataFrame(rows)
df.to_csv(base_dir / 'data' / 'manifest.csv', index=False)
print(f"Success! manifest.csv created with {len(df)} images.")