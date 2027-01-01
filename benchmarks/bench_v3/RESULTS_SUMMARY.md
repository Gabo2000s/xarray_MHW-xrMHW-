# bench_v3 results

The main values of the benchmark, with their source and formula. Runs of 5 November 2026
on host `Gabo` (Intel Core i7-13700H, 14 physical cores, 63.7 GiB RAM, Windows), xrMHW 3.0.0
(editable install), input read from an external USB drive (E:), temporary output on E:.

| Run | Script and phase | Results |
|---|---|---|
| 1 | `benchmark_xrMHW_v3_3.py --phase reference --ref-side 16 --xmhw-scheduler both` | `bench_v3_reference_Gabo.csv/.json` |
| 2 | `benchmark_xrMHW_v3_3.py --phase ceiling --chunk-side 4 --write-format zarr` (threads) | `bench_v3_ceiling_Gabo.csv/.json` |
| 3 | `benchmark_xrMHW_v3_3.py --phase ceiling --ceiling-workers 14 --chunk-side 8 --write-format zarr` | `../bench_v3_proc/bench_v3_ceiling_Gabo.csv/.json` |
| 4 | `bench_storage.py --workers 14 --chunk-side 8` | `bench_v3_storage_Gabo.csv/.json` |

Full domain: 33 × 97 × 109 = 348,909 cells × 12,017 days = 4.193 × 10⁹ grid-cell time
steps, 31.24 GiB decoded (float64). Reference subset: 16 × 16 = 256 surface cells.
GiB = 2³⁰ bytes; minutes = seconds / 60.

## Values

| Quantity | Rounded | Exact | Source (file: column) | Formula |
|---|---|---|---|---|
| marineHeatWaves / xrMHW run time | 15.6 | 15.62 | reference: `seconds` | marineHeatWaves [cell by cell] 20.02 s / xrMHW 1.282 s |
| xmhw / xrMHW run time, synchronous | 93.6 | 93.64 | reference: `seconds` | xmhw [grid, synchronous] 120.07 s / xrMHW 1.282 s |
| xmhw / xrMHW run time, threads | 113 | 112.91 | reference: `seconds` | xmhw [grid, threads] 144.77 s / xrMHW 1.282 s |
| Share of the xmhw run spent on the threshold (%) | 91 | 90.64 | reference: `threshold_s`, `seconds` | 100 × 108.84 s / 120.07 s (synchronous run; 90.2 with threads) |
| Threads: detection, cold cache (min) | 11.5 | 11.487 | ceiling (threads): `detect_cold_s` | 689.23 s / 60 |
| Threads: write (min) | 1.4 | 1.370 | ceiling (threads): `write_s` | 82.19 s / 60 (resolved: 11% of `total_warm_s`) |
| Threads: detection and write (min) | 12.9 | 12.857 | ceiling (threads): `end_to_end_est_s` | (689.23 + 82.19) s / 60 |
| Threads: peak memory (GiB) | 3.8 | 3.784 | ceiling (threads): `peak_rss_bytes` | 4,062,568,448 B / 2³⁰ |
| Threads: rate (million cell time steps per second) | 6.08 | 6.083 | ceiling (threads): `detect_cold_s` | 4.193 × 10⁹ / 689.23 s / 10⁶ (panel B) |
| Processes: detection, cold cache (min) | 4.1 | 4.118 | ceiling (processes): `detect_cold_s` | 247.09 s / 60 |
| Processes: write (min) | 0.05 | 0.047 | ceiling (processes): `write_s` | 2.82 s / 60; **not resolved**, see note 1 |
| Processes: detection and write (min) | 4.2 | 4.165 | ceiling (processes): `end_to_end_est_s` | (247.09 + 2.82) s / 60 |
| Processes: peak memory (GiB) | 22.5 | 22.483 | ceiling (processes): `peak_rss_bytes` | 24,140,754,944 B / 2³⁰ (figure label: 22.5) |
| Processes: rate (million cell time steps per second) | 17.0 | 16.969 | ceiling (processes): `detect_cold_s` | 4.193 × 10⁹ / 247.09 s / 10⁶ |
| Processes: speed-up over one core | 6.95 | 6.954 | - | 16.969 / 2.44 |
| netCDF-4, uncompressed (GiB) | 17.2 | 17.208 | storage: case `a`, `bytes` | 18,476,708,123 B / 2³⁰; see note 2 |
| netCDF-4 with zlib (GiB) | 1.29 | 1.285 | storage: case `b`, `bytes` | 1,379,845,315 B / 2³⁰ |
| Zarr (GiB) | 1.13 | 1.129 | storage: case `c`, `bytes` | 1,212,077,932 B / 2³⁰ |
| Zarr codec | Zstandard | - | storage: `codec` | `ZstdCodec(level=0, checksum=False)`, zarr-python 3.1.5 default, Zarr format 3; level 0 is Zstd's default level, 3 |
| Uncompressed netCDF-4 / Zarr size | 15 | 15.24 | storage: `ratio_nc_raw_over_zarr` | 17.208 / 1.129 (13.39 against netCDF-4 with zlib: 17.208 / 1.285) |
| Share of ocean cell-days in an event | 9.4% | 9.353% | storage: `event_fraction_of_ocean_cell_days` | 325,817,171 event cell-days / (289,878 ocean cells × 12,017 days) |

## Checks on the runs

- **Cold cache.** `cold_over_warm` is 1.036 with threads and 1.448 with processes. The
  drive was ejected and reconnected before run 3, and the processes run shows the cold read
  clearly. With threads the computation dominates, so a value close to 1 is expected.
- **Writes.** No write errors. The threads write (82.2 s) is resolved. The processes write
  (2.82 s) is under the 2% resolution limit (3.47 s of `total_warm_s` = 173.4 s), so
  `write_resolved = False`.
- **Event counts, 256 cells.** xrMHW and marineHeatWaves agree in all 256 cells (19,984
  events each). xrMHW and xmhw differ in 22 of 256 cells, by at most 2 events, with
  19,984 against 19,985 events in total.
- **Storage.** Zarr chose `ZstdCodec(level=0)`. All four cases use the same chunks,
  `{depth: 33, latitude: 8, longitude: 8, time: 12017}`. Copies a–c read a source store
  that had just been written, so their times are write times from a warm source: netCDF
  uncompressed 225 s, netCDF zlib 53 s, Zarr 9 s.

## Notes

1. **Write time with processes.** The difference between the two warm passes, 2.8 s, is
   below the 2% resolution limit, so the 0.05 min is within measurement noise.
2. **Uncompressed netCDF is padded.** 17.2 GiB is 10% more than the 15.62 GiB of float32
   data. Chunks of 8 do not divide 97 or 109, so the 13 × 14 chunks cover 104 × 112
   cells, and HDF5 allocates the edge chunks in full: 33 × 104 × 112 × 12,017 × 4 B =
   18,476,570,112 B, which matches the file to within its metadata. Measured against the
   data size, Zarr is 13.8 times smaller rather than 15.2.
3. **Single-core rate.** The 2.44 million grid-cell time steps per second used for the
   speed-up is the mean of the scaling runs in `bench_v2`. On the 256 reference cells
   xrMHW runs at 2.40 million; the two agree within the 10% coefficient of variation of
   the scaling runs.
