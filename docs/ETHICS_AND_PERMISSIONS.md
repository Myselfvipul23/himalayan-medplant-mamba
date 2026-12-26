# Ethics, permissions and conservation

This is a practical checklist, not legal advice. Rules differ by country and state and change often.

## Flying drones
* In India, drone operation is governed by the Drone Rules (2021 and later amendments) and the Digital Sky
  platform (airspace zones, registration/permissions as applicable). Check the current rules before flying.
* Forests, national parks, sanctuaries and areas near borders or military sites usually need **separate written
  permission** from the forest department / local authority. Himalayan border districts are often restricted.
  Apply weeks ahead and involve a university or institute as a sponsor if you can.
* Keep line of sight, avoid wildlife nesting areas, and respect weather and altitude limits of your airframe.

## Conservation
* Several target species (e.g. *Nardostachys jatamansi*, *Picrorhiza kurroa*, *Swertia chirayita*) are threatened by
  over-collection. A map of where they grow is a poaching map.
* Never publish precise GPS positions, flight paths over populations, or high-resolution orthomosaics with
  coordinates. Coarsen locations (this repo stores 0.1 degree) and keep raw field data private.
* Do not harvest. If you need reference specimens, work with a herbarium or the forest department.

## Data and people
* iNaturalist photos keep their licences (kept in `manifest.csv`). Use only licences compatible with your use and
  credit observers. Do not redistribute the images in your repo (`data/` is git-ignored).
* If villagers or traditional knowledge holders help with field work, agree on credit and how knowledge is used.

## Model use
* The model can be wrong: look-alikes (e.g. *Aconitum* is toxic) matter. Never use predictions to decide what to
  eat or use medicinally. Report per-class errors honestly.
