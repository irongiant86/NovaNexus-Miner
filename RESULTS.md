# Historical observations on one Jetson Orin Nano 8 GB Super

FW/s means forward work per second. These short measurements belong to the baseline deployment. The original successful miner achieved approximately 1.53 gross FW/s. A separate production CTA observation was 3.0925 gross and 2.9399 effective FW/s with 8/8 official vectors reported. Gross, effective and useful rates have different timing or stale-work treatment. Do not mix observation windows.

| Controlled B8 screen | Median seconds | Resident / NVMe MiB | Treatment |
|---|---:|---:|---|
| A1 XPanels | 2.543335 | 4480 / 1664 | matched |
| B1 CTA | 2.492472 | 4480 / 1664 | matched |
| B2 CTA | 2.493483 | 4480 / 1664 | matched |
| A2 XPanels | 2.550390 | 4288 / 1856 | excluded |

Each median uses three timed batches. The split changed for A2, leaving the full ABBA comparison inconclusive. The separate varied-input check reported 13 byte-exact outputs across startup, B4/B8 and post-cancel runs, plus successful cancellation.

| Ten-minute live comparison | Useful FW/s | Sampled module W | Approx. J/FW |
|---|---:|---:|---:|
| XPanels | 2.9038 | 23.169 | 7.979 |
| CTA | 2.9321 | 21.883 | 7.463 |
| Reported change | +0.97% | −5.55% | −6.47% |

Approximate energy per useful work unit divides sampled module power by useful throughput. The measured change fell below the original +2% performance threshold. No statistically established sustained speedup, measured L2 traffic reduction, wall-power measurement or profitability guarantee follows from these results. The new packaging has no measured performance yet.

## Public candidate hardware acceptance, 28 December 2026

A fresh source build was tested during isolated maintenance on the same Jetson Orin Nano 8 GB Super. The original miner was paused and restored; lab services were removed.

| Check | Result |
|---|---|
| ARM64 native build, shared CUDA runtime | PASS |
| GPU instruction encodings versus deployed CTA | 14 kernels identical |
| Official consensus vectors | 8/8 in each of three offline runs |
| Reference and candidate outputs | 5 files, 64 MiB total, byte-identical |
| Varied GO4/GO8 and cancellation/restart sequence | PASS |
| Resident / streamed weights | 4480 / 1664 MiB |
| Post-test binary checksums | PASS |
| Supervised telemetry | 577 samples |
| Maximum sampled module power | 21.823 W |
| Maximum sampled chip temperature | 67.72 C |
| Minimum available RAM | 1688 MiB |

These are offline correctness and resource observations, not live performance or settlement measurements. The original production and watchdog services reported active after cleanup. The scope does not include comprehensive negative fault integration, release archive acceptance or live pool credit. Other storage and hardware combinations remain untested.
