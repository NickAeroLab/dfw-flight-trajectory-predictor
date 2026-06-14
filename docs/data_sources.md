# Data Source Notes

## V1 Dataset

The current app uses a generated DFW arrivals fallback dataset. It is not
presented as real ADS-B surveillance data. The goal is to make the full product
work end-to-end while avoiding a blocker on OpenSky historical access.

The generated dataset includes:

- DFW arrivals only.
- Commercial-style aircraft labels.
- Latitude, longitude, local nautical-mile coordinates, altitude, speed,
  vertical rate, track angle, and route labels.
- Enough replay history to train and test five-minute trajectory prediction.

## Real Data Upgrade

The preferred real-data path is OpenSky/traffic:

- OpenSky API: https://opensky-network.org/data/api
- OpenSky scientific datasets: https://opensky-network.org/data/scientific
- OpenSky historical database: https://opensky-network.org/data/trino
- traffic OpenSky database docs: https://traffic-viz.github.io/data_sources/opensky_db.html

The future real-data importer should produce the same core columns as
`data/processed/dfw_arrivals_replay.csv`, then the existing feature/model/app
pipeline can stay mostly unchanged.

## Honesty Rule

Do not call synthetic fallback data "real ADS-B data" in the app, README,
LinkedIn post, or resume. The current wording should remain:

- "ADS-B-style"
- "synthetic DFW arrivals fallback"
- "ready for OpenSky/traffic upgrade"
