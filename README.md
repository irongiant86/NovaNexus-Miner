# NovaNexus Miner · v0.9.0

**Optimized ARM64 CUDA source preview for Common Foundry ForgeMatrix V4.**

NovaNexus focuses on exact ForgeMatrix forward work on memory-constrained NVIDIA Jetson devices. One Jetson Orin Nano 8 GB Super has passed native compilation, offline GPU consensus checks and a short real-pool connectivity screen. This is the first public source-only development release, not a production-supported miner. No precompiled binaries or model weights are distributed.

## What makes NovaNexus different?

- Native ARM64 and SM87 Tensor Core execution with eight nonces per batch.
- Adaptive hybrid storage: up to 4480 MiB of resident weights and streamed remaining layers.
- Packed weight and activation panels, folded GEMM residues, Fold24 arithmetic and cyclic CTA scheduling.
- Five-stage CUTLASS pipeline, overlapping CPU preparation and validation, and job-aware cancellation.
- Exact official vector checks, pinned TLS 1.3, explicit operator payout and fail-closed thermal and memory safeguards.

## Measured results on one Jetson

| Observation | Result |
|---|---:|
| Original historical baseline | approximately 1.53 gross FW/s |
| Historical CTA deployment | 3.0925 gross / 2.9399 effective FW/s |
| Public source short live screen | 3.0474 gross / 2.9222 useful FW/s |
| Official offline vectors | 8/8 |
| Independent reference comparison | 5 files, 64 MiB byte-identical |

In the historical ten-minute comparison, CTA used approximately 6.47% less sampled module energy per useful work unit than XPanels. This is a short observation, not an independently established sustained speedup. See [measurements and limitations](RESULTS.md).

## Requirements and limitations

- NVIDIA Jetson Orin Nano 8 GB Super, JetPack 6 family, ARM64, CUDA 12.6 and CUTLASS 3.8.0. Other hardware and software configurations have not been validated.
- Directly attached, adequately cooled NVMe supporting direct I/O; at least 7 GiB of free scratch space, plus space for the separate 6.44 GB verified model. SD-only and USB SSD operation are not validated or supported.
- CPython 3.10, the pinned Python dependencies, systemd cgroup v2, working chip telemetry and an NVMe SMART watchdog.

The real-pool screen received jobs and evaluated 560 work units, but stopped safely when the SSD watchdog triggered. No accepted real share, settlement or long-duration stability claim follows. Do not use this preview unattended or in production. Keep the approved thermal thresholds and never run alongside another miner.

## Review and build

From a clean source root, verify the SHA-256 of SHA256SUMS against an independently authenticated value. With CPython 3.10 and GNU tools, run

```sh
sha256sum --strict -c SHA256SUMS
python3 -I -B tests/test_cpu.py
python3 -I -B tests/test_vectors.py
python3 -I -B tests/test_guards.py
bash -n build.sh
```

These CPU checks use no CUDA worker, native library, real pool or model. They inspect exact arithmetic, tiling, output placement, official vector layouts and mocked guard failures. Keep assertions enabled.

- [Model and protocol inputs](MODEL.md): authenticated source references, identity and model verification.
- [Build and operating instructions](OPERATIONS.md): dependency pins, native build, private configuration, offline service and safeguards.
- [Offline acceptance](ACCEPTANCE.md): supervised device validation and remaining fault tests.
- [Release criteria](RELEASE.md): source review versus fully tested live and binary release.

The example configuration is deliberately fail-closed. Supply your own public payout and independently authenticated pool pin. Never enter private keys. The reviewed controller has no embedded developer-fee destination. This finding excludes dependencies, pool fees and settlement.

## License and attribution

Original authorized NovaNexus contributions are offered under the [MIT license](LICENSE). See [third-party notices](NOTICES.md) for Common Foundry, FreeForgeMiner, NVIDIA CUTLASS and the separately licensed external dependencies. Contributions and independent reproducibility reports are welcome.
