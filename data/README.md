# data/

Created by the scripts; git-ignored.

```
data/raw/inat/<species>/<obs>_<photo>.jpg   downloaded photos (original licences apply)
data/manifest.csv                           path,label,species,obs_id,photo_id,license,attribution,lat,lng,cell,obscured,observed_on,source[,split]
data/split_summary.csv                      images per class and split
data/drone/                                 your own drone data (see docs/DRONE_DATA_GUIDE.md)
```
Coordinates are stored at 0.1 degree only. iNaturalist already obscures locations of threatened taxa.
Don't publish this folder: it contains other people's photos.
