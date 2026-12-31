# Passage Weather

Keeps a local, unrounded copy of the world's past weather and past forecasts, laid out so that ten years at one place can be read in seconds. It is the weather archive behind Passage Windows, a planned tool of [Voyage Atlas](https://github.com/Peter-Petrik/voyage-atlas) that shows how past weather treated a passage; the routing engine joins it in a later version. It is written for anyone who runs a server with a few terabytes to spare.

## Project Status

In development. The archive works; the routing engine is not here yet. Changes are listed in the [changelog](CHANGELOG.md), and problems go to the [issue tracker](https://github.com/Peter-Petrik/passage-weather/issues).

## Features

- Stores only data that its source has made final, and never changes what it has stored.
- Keeps every value as published, without rounding. Each stored period is read back and compared with the download before it counts as held.
- Adds each piece as soon as it is final, in the size the source releases it: weather by the month, forecasts by the day.
- Says what it holds, and what it lacks, in one file that any program can read.
- Keeps to a speed limit and a time limit, and continues where it stopped.
- Takes a new source in a known format from a short description file.

## Sources

| Source | Covers | Grid | Stored by |
|---|---|---|---|
| `era5` | ERA5 past weather, hourly, 17 fields, from 1980 | 0.25° | month, about three months behind |
| `ecmwf-forecast-0p25` | ECMWF main forecast of 12 UTC, 8 fields, from 2 February 2024, gusts from 12 November 2024 | 0.25° | day, one day behind |
| `ecmwf-forecast-0p4` | The same, 7 fields, 21 January 2022 to 1 February 2024 | 0.4° | day |
| `ecmwf-forecast-2016` | The same, wind and pressure every 6 hours, 2016 to 10 January 2023 | 0.25° | day |

The fields of each source, with their units, are in [`archive/sources`](archive/sources). The order in which they are gathered is in [`archive/plan.toml`](archive/plan.toml).

One month of ERA5 took 18 GB to download and 12 GB to keep for September 2026, and 25 GB and 21 GB for January 1980. From 1980 to 2026 that comes to roughly 7 to 12 TB; the forecasts come to about 1.3 TB. At 315 Mbit/s, January 1980 took 17 minutes.

## Prerequisites

- Docker, or Python 3.13 with the packages in `requirements.txt`.
- A folder with room for the data. While a period is being stored, it needs up to 6 GB more.

## Quick Start

1. Create a folder for the archive, owned by the user the container runs as.
2. Store one month of ERA5, limited to 300 Mbit/s:

   ```bash
   docker run --rm --user 1000:1000 --volume /srv/weather:/data ghcr.io/peter-petrik/passage-weather:0.1.0 run --source era5 --period 2026-09
   ```

3. Show what is held:

   ```bash
   docker run --rm --user 1000:1000 --volume /srv/weather:/data ghcr.io/peter-petrik/passage-weather:0.1.0 status
   ```

4. Run it daily without `--source` and `--period` to gather everything in the plan.

## Commands

| Command | What it does |
|---|---|
| `run` | Stores what is final at the sources and not held yet. `--hours` (22) is how long it may start new work, `--megabits` (300) the speed limit, `--keep-free-tb` (0.1) the free space it leaves, `--source` and `--period` narrow the plan down. |
| `status` | Shows `status.json` as a short table. |
| `verify` | Compares the stored files with their checksums. |
| `compare` | Fetches a random sample from the source again and compares every value with what is stored. |

Each command ends with exit code 0 when all is well and 1 when something needs attention. The first line of what `run` prints then names the first problem, so that a monitor can show it; `verify` and `compare` list what is wrong and end with a count.

## Technical Details

### Files

```text
status.json                              what is held and what is on offer
<source>/<field>/<year>/<period>.zarr    the values: a Zarr v3 group
<source>/<field>/<year>/<period>.json    its manifest: gaps, sizes and checksums
```

The period is a month (`2026-09`) or a day (`2026-12-29`). A period without its manifest is not held. Any Zarr v3 library opens the data, for example xarray in Python:

```python
import xarray
month = xarray.open_zarr("/srv/weather/era5/u10/2026/2026-09.zarr", consolidated=False)
month.u10.sel(latitude=38.5, longitude=350)
```

Values are 32-bit floating point numbers in squares of 24 by 24 grid cells, each square holding every hour of the period. Forecasts have two time axes: `run`, when the forecast was issued, and `step`, the hours after it. Coordinates are kept as each source gives them, so ERA5's longitudes run from 0 to 360 and those of the newer forecasts from -180 to 180.

ERA5 and the forecasts from 2016 are kept bit for bit. ECMWF packs its newer forecasts as whole numbers with a scale; the archive keeps the values that ecCodes, ECMWF's own library, unpacks from them, as 32-bit numbers.

### status.json

For each source, `latest` is the newest day held of every field, and `source_offers` gives `final_to`, the newest final day at the source, and `newest`, which includes preliminary data. For each field, `held` lists the stretches of days held, `absent_at_source` the days that were never published, and `incomplete_at_source` the days held of which the source lacks at least one hour or step. `last_run` says how the last run ended, with its problems.

### Gaps

A gap is never filled in, and never accepted without a person. A period of which anything is missing at the source is not stored; every run tries it again and reports it, because a source that has moved, or a passing fault, looks just like a gap. Once a gap is known to be real, the description of the source names the period, a day or a month as that source is stored:

- `absent = ["2023-04-26"]`, for the source or for one field: the period does not exist and is no longer looked for.
- `incomplete = { "2023-05-03" = 2 }`, for one field: the period is stored even if up to that many of its hours or steps are missing, and `status.json` lists it.

### Adding a source

A record in one of the formats that [`archive/readers.py`](archive/readers.py) knows needs a description in `archive/sources` and a line in `archive/plan.toml`. Another format needs a reader there: a class with four short methods, listed at the top of that file.

## Future Enhancements

Not present yet:

- Currents from Copernicus Marine.
- Records with finer grids for single regions, such as NORA3 for the Norwegian Sea.
- The routing engine.

## Support

Problems and questions go to the [issue tracker](https://github.com/Peter-Petrik/passage-weather/issues).

## License

[GPL-3.0-or-later](LICENSE).

The data keep their own terms and credits, which are written into every stored file and into `status.json`. ERA5 contains modified Copernicus Climate Change Service information. The forecasts contain modified ECMWF data. Neither the European Commission nor ECMWF is responsible for any use that may be made of the information.
