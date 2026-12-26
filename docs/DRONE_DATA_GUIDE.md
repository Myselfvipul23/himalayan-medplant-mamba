# Collecting and labelling real drone data

The iNaturalist data trains the classifier, but the project goal is drone imagery. Real aerial data is the
bottleneck, so plan it early. The numbers below are starting points to tune, not rules.

## Realistic targets
* Easiest: trees/shrubs with distinctive crowns or flowers (yew, rhododendron, sea buckthorn, barberry, ephedra).
* Medium: large herbs in open alpine meadows or slopes when flowering (rhubarb, Saussurea).
* Hardest: small understory herbs. Consider ground-level or very low-altitude imaging (a few metres) for these.

## Flight protocol
* Fly the same site at several altitudes (e.g. ~5, 10, 20 m above ground) to build a ground-sampling-distance
  (GSD) curve. For small herbs aim for roughly 1 cm/px or better. For canopies 2-5 cm/px may be enough.
* Capture in and out of flowering season, and in different light (overcast vs sun). Save raw frames, EXIF and
  flight logs. Use nadir shots plus some oblique ones. Avoid heavy motion blur (fast shutter, slow speed).
* For every target plant, take a **ground photo + GPS** and have a botanist confirm the species. Drone labels are
  only as good as this verification.

## Labelling
* Tool: CVAT or Label Studio. Boxes for the detector (class-agnostic "plant patch" or per-species), polygons if you
  also want masks for the `mask_energy` XAI test.
* YOLO format works directly with ultralytics. Train a patch detector, then pass `--detector weights.pt` to
  `medplant.pipeline.two_stage`.
* Add a **background** class (rock, snow, grass, shadows) from your own frames. Without it the classifier will
  force every tile into a species.

## Splitting and evaluation
* Split by **flight / site / day**, never by random tiles from the same orthomosaic (neighbouring tiles leak).
* Report accuracy per altitude and per species. Compare the simulated-altitude results (`--robustness`) with real
  drone results to see how well the simulation transfers.
