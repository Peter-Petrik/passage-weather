# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added
- **Weather Archive**: One command, run daily, stores what public weather records have made final and the archive does not hold yet. It starts with the newest data, works for a set number of hours, and continues on the next run.
- **ERA5**: 17 hourly fields for the whole globe (wind, gusts, pressure, temperature, rain, sea temperature, ice, waves, swell and wind sea), a month at a time. Only final months are taken; preliminary ones wait.
- **Past ECMWF Forecasts**: The main forecast of 12 UTC as issued, from 2016, a day at a time: wind and pressure throughout, waves from January 2022, gusts from November 2024.
- **Unrounded Values**: Nothing is rounded or filled in. ERA5 is kept bit for bit; ECMWF's packed forecasts are kept as ecCodes unpacks them, as 32-bit numbers. Each stored period is read back and compared with the download, value by value, before it counts as held, and is never changed afterwards.
- **Status File**: `status.json` gives the newest day held and offered, and every gap, for each source and field, so that any program can tell how recent the data is.
- **Checks**: `verify` compares stored files with their checksums; `compare` fetches a sample from the source again and compares every value.

[0.1.0]: https://github.com/Peter-Petrik/passage-weather/releases/tag/v0.1.0
