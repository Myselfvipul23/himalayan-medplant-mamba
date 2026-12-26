#!/usr/bin/env python
"""Download CC-licensed, research-grade iNaturalist photos for the species in configs/species.yaml.

  python scripts/download_inat.py --species configs/species.yaml --out data --max-per-species 400

Writes images to  data/raw/inat/<species>/<obs>_<photo>.jpg  and a manifest at  data/manifest.csv.
Be polite to the API (~1 request/second is used) and respect each photo's licence: the manifest keeps the
licence and attribution so you can credit observers. Coordinates are stored only at coarse (0.1 deg)
resolution; do NOT publish precise locations of threatened species.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yaml
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medplant.utils import slugify  # noqa: E402

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "medplant-research/0.1 (student project; contact: see repository README)"}
COLUMNS = ["path", "label", "species", "obs_id", "photo_id", "license", "attribution",
           "lat", "lng", "cell", "obscured", "observed_on", "source"]


def get_json(session, url, params, retries=4):
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


def resolve_taxon(session, name, synonyms):
    for cand in [name, *synonyms]:
        data = get_json(session, f"{API}/taxa", {"q": cand, "rank": "species", "per_page": 5})
        for t in data.get("results", []):
            if t.get("name", "").lower() == cand.lower() or t.get("matched_term", "").lower() == cand.lower():
                return t["id"], t["name"]
        time.sleep(1.0)
    return None, None


def iter_observations(session, taxon_id, bbox, photo_license, max_obs):
    id_below, got = None, 0
    while got < max_obs:
        params = dict(taxon_id=taxon_id, quality_grade="research", photos="true", photo_license=photo_license,
                      per_page=200, order_by="id", order="desc", **bbox)
        if id_below:
            params["id_below"] = id_below
        results = get_json(session, f"{API}/observations", params).get("results", [])
        if not results:
            return
        for obs in results:
            yield obs
        got += len(results)
        id_below = results[-1]["id"]
        time.sleep(1.1)


def download_image(args):
    url, dest = args
    if dest.exists():
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        with Image.open(dest) as im:  # validate
            if min(im.size) < 100:
                raise ValueError("too small")
        return True
    except Exception:
        dest.unlink(missing_ok=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="configs/species.yaml")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-per-species", type=int, default=400, help="max images per species")
    ap.add_argument("--photos-per-obs", type=int, default=2)
    ap.add_argument("--size", default="medium", choices=["medium", "large"])
    ap.add_argument("--licenses", default="cc0,cc-by,cc-by-nc")
    ap.add_argument("--min-images", type=int, default=60, help="warn if a species ends up below this")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.species))
    bbox = cfg["region"]["bbox"]
    out = Path(args.out)
    manifest_path = out / "manifest.csv"
    rows = pd.read_csv(manifest_path).to_dict("records") if manifest_path.exists() else []
    seen_photos = {int(r["photo_id"]) for r in rows}
    session = requests.Session()
    session.headers.update(HEADERS)

    for sp in sorted(cfg["species"], key=lambda s: s["id"]):
        taxon_id, resolved = resolve_taxon(session, sp["name"], sp.get("synonyms", []))
        if taxon_id is None:
            print(f"[WARN] could not resolve '{sp['name']}' on iNaturalist - check the name/synonyms")
            continue
        print(f"[{sp['id']:2d}] {sp['name']} -> iNat taxon {taxon_id} ({resolved})")
        slug = slugify(sp["name"])
        jobs, meta = [], []
        n_have = sum(1 for r in rows if r["label"] == sp["id"])
        for obs in iter_observations(session, taxon_id, bbox, args.licenses, args.max_per_species):
            if n_have + len(jobs) >= args.max_per_species:
                break
            loc = obs.get("location")
            lat, lng = (round(float(v), 1) for v in loc.split(",")) if loc else (None, None)
            cell = (f"{math.floor(lat / 0.5)}_{math.floor(lng / 0.5)}" if lat is not None else f"na_{obs['id']}")
            for ph in obs.get("photos", [])[: args.photos_per_obs]:
                if not ph.get("license_code") or ph["id"] in seen_photos:
                    continue
                url = ph["url"].rsplit("/", 1)
                url = f"{url[0]}/{url[1].replace('square', args.size)}"
                rel = f"raw/inat/{slug}/{obs['id']}_{ph['id']}.jpg"
                jobs.append((url, out / rel))
                meta.append({"path": rel, "label": sp["id"], "species": sp["name"], "obs_id": obs["id"],
                             "photo_id": ph["id"], "license": ph["license_code"], "attribution": ph.get("attribution", ""),
                             "lat": lat, "lng": lng, "cell": cell, "obscured": bool(obs.get("obscured")),
                             "observed_on": obs.get("observed_on"), "source": "inaturalist"})
        with ThreadPoolExecutor(8) as ex:
            ok = list(tqdm(ex.map(download_image, jobs), total=len(jobs), desc=f"  images {sp['name']}"))
        for m, good in zip(meta, ok):
            if good:
                rows.append(m)
                seen_photos.add(m["photo_id"])
        pd.DataFrame(rows, columns=COLUMNS).to_csv(manifest_path, index=False)  # checkpoint after each species

    df = pd.DataFrame(rows, columns=COLUMNS)
    print("\nImages per species:")
    counts = df.groupby("species").size().sort_values()
    print(counts.to_string())
    for name, n in counts.items():
        if n < args.min_images:
            print(f"[WARN] {name} has only {n} images - consider more sources (GBIF, field photos) or dropping it")
    print(f"\nManifest: {manifest_path}  ({len(df)} images). Next: python scripts/make_splits.py")


if __name__ == "__main__":
    main()
