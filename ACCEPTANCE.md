# Offline acceptance on an isolated spare

**Scoped native build and offline GPU screening passed on one board.** See [recorded evidence](RESULTS.md). The full negative-test and release gates remain open. Further testing requires separate operator approval. Use only an equivalent idle Jetson Orin Nano 8 GB Super with the verified image, reviewed inputs and adequate cooling. Keep production untouched. Never point a test unit at a working installation, reuse a service name on an occupied board, change clocks, raise power limits or relax guards. Disconnect networking physically and retain PrivateNetwork and IPAddressDeny. Stop at any missing prerequisite.

## Bound the work

1. Record approved tool, image, model, input, source and installed CTA executable digests. Authenticate the full dependency lock and [identity](MODEL.md). Run all CPU tests including the real configuration form of the vector test. Authenticate the installed CTA comparator on the spare independently. If it is unavailable, the comparison is blocked.
2. Use a disposable build directory and the clean [build command](OPERATIONS.md) under a supervised non-root cgroup with 5 GiB memory maximum, zero swap and a 30-minute wall limit. Monitor RAM, storage, power and thermals throughout, including compilation. Inspect both ELF files with `readelf -h -d -S`. Require AArch64 little-endian, shared libcudart.so.12 for the worker, no unexpected NEEDED, RPATH, RUNPATH, debug or private path data. Verify actual runtime versions and resolved library paths. No bundled CUDA runtime.
3. Set a 60-minute overall lab limit including compilation. Cap each GPU unit invocation with `RuntimeMaxSec=600`, stop timeout 30 seconds, no restart. Worker parity must finish within 300 seconds, each command within 20 seconds. Run sequentially, with full shutdown and cool checks between runs. Abort on a timeout, mismatch, missing telemetry or unsafe condition. Schedule additional tests separately if the budget expires.
4. Independently monitor the approved stock power mode, supply rating, VDD_IN samples, thermal throttling and brownouts. Agree a numeric board power ceiling with the operator before starting. Abort if exceeded. The controller displays power when present and does not enforce a watt limit. Require valid SMART samples, controller-to-partition mapping, direct I/O, at least 7 GiB free scratch before each run, no storage errors, and reserve space for outputs. Require sensor 1 below 353 K at start and below 357 K in operation, composite below 353 K, monitored chip temperatures below 82 °C and fresh readings within eight seconds. Retain the 5 GiB cgroup ceiling and zero swap. Check 2,048 MiB free CUDA at start, the 70 × 64 MiB cache cap, 1,664/1,600 MiB adaptive checks and the 900 MiB available RAM floor. Stop on memory pressure, OOM, unexplained throttling or sensor loss.

## Run only the offline paths

* Prepare two unused read-only test prefixes with identical reviewed Python files, data, validator, harness and dependencies. For the comparator prefix alone, have the lab administrator stage the authenticated installed CTA worker from the spare as build/worker. Verify it against the installation digest. The second prefix uses only the newly built outputs. Use the same verified read-only model and a dedicated private NVMe scratch directory. Keep config out of both prefixes.
* In each prefix run the CPU `check` from [operations](OPERATIONS.md). With the candidate prefix, supervise the unchanged parity entry via the isolated unit. Require startup checks, eight individual matches, `CMFD CONSENSUS PARITY: 8/8 OK`, no pool creation and clean exit.
* For the comparison only, use the same guarded unit and privileges with the following replacement ExecStart lines **one at a time**. Use the comparator prefix for record and the candidate prefix for compare. Review all substitutions and verify the units before starting each. Keep the network blocked throughout.

```ini
ExecStart=@PYTHON@ -I -B -u @PREFIX@/tests/accept_device.py record @CONFIG@
```

```ini
ExecStart=@PYTHON@ -I -B -u @PREFIX@/tests/accept_device.py compare @CONFIG@
```

The [harness](tests/accept_device.py) checks all eight official final and work digests, records startup bytes, runs GO4 and GO8 with distinct blocks and nonce starts including wraparound, then requests GO8 cancellation after 100 ms. Require BATCH_CANCELLED with no final or partial output. Repeat the cancelled input and run another GO4. Require the exact same 2,097,152 bytes per slot on both workers, canonical fields, five matching output files, sequence completion and zero exit. Keep the fresh acceptance-cta directory private and unchanged between runs. Never reuse an earlier record. After verifying both runs and full process shutdown, remove only the known lab outputs. Restore the offline parity template.

## Negative tests and exit criteria

The compiled validator, simulated output I/O failure and real loopback TLS pin refusal and synthetic exchange have passed in a scoped lab review. A short real-pool test also demonstrated actual SSD watchdog shutdown and recovery. These observations do not replace the remaining fault integration checks or credit verification.

* With test fixtures, reject invalid lengths, noncanonical field words (including the modulus at first and last positions), wrong pins, malformed protocol, wrong payout, stale session and switched jobs. Exercise the compiled validator with null, truncated, oversized, all-zero, modulus-minus-one and invalid inputs. Use only a local isolated mock peer for integration tests. Require pin refusal before hello and no stale or duplicate submission.
* In disposable lab fixtures inject wrong watchdog binding, stopped watchdog, wrong NVMe mapping, insufficient free-space readings, direct-I/O failure, SMART warnings, sensor loss, stale or hot readings and low-memory reports. Verify refusal or bounded cgroup shutdown, including SIGTERM during startup and active work. Never heat hardware, fill disks or exhaust memory deliberately. Use simulated readings or a separately reviewed fault harness. Do not weaken the tested production guards.
* Confirm no live worker, sensor, watchdog, open scratch descriptors or network traffic remains. Check the original installation hashes and service state are unchanged. Retain only sanitized summaries and artifact hashes for review. A failed, skipped or unbounded check blocks binary acceptance. Passing this procedure gives no permission to mine or publish.
