# NovaNexus Miner · v0.1.0-alpha.1

**Offline-tested source preview. Public release and live use remain blocked.** This is an ARM64 SM87 CUDA worker and Python controller for Common Foundry ForgeMatrix V4. Historical measurements cover one Jetson Orin Nano 8 GB Super. The native build and isolated offline GPU comparison passed on that board. See [measurements and hardware evidence](RESULTS.md). Live pool acceptance and the remaining release gates are pending. No other hardware or software combination is claimed.

The CTA worker evaluates eight nonces per batch. It keeps up to 4,480 MiB of weights resident and reads the balance from NVMe. The adaptive split depends on free memory. This alpha requires directly attached NVMe; SD-only and USB SSD operation are not validated or supported. Expect sustained reads, heat, power use and risks of instability or lost payouts. Never run alongside another miner.

Original NovaNexus contributions are licensed under [MIT](LICENSE). See [third-party attribution](NOTICES.md) for separate rights and remaining checks.

## Review offline

From a clean source root, verify the SHA-256 of SHA256SUMS against an independently authenticated value. With CPython 3.10 and GNU tools, run

```sh
sha256sum --strict -c SHA256SUMS
python3 -I -B tests/test_cpu.py
python3 -I -B tests/test_vectors.py
python3 -I -B tests/test_guards.py
bash -n build.sh
```

These CPU checks use no CUDA worker, native library, real pool or model. They reconstruct the exact patch, model B1/B4/B8 scheduling and arithmetic, check the official vector file and eight preimage layouts, and exercise failures with mocks. The default vector test uses a synthetic parameter and mocked hashing. Keep assertions enabled.

## Before any device use

1. Resolve [rights and provenance](NOTICES.md), confirm the [verified V4 work parameter](MODEL.md) and use the [hash-locked dependencies](OPERATIONS.md). The upstream vectors and model checksums are included. No model bank is included.
2. Follow [installation and safeguards](OPERATIONS.md) only after operator authorization. The example fails closed. Each user supplies a valid public payout, anonymous worker label, numeric pool address and independently authenticated TLS leaf pin. Never enter private keys.
3. Pass [offline acceptance](ACCEPTANCE.md) on an isolated spare. The service template runs parity only. Live testing requires separate approval.
4. Review the [single-device measurements](RESULTS.md) and [release checklist](RELEASE.md).

In the reviewed source the only pool hello sends the configured payout. There is no embedded developer-fee destination or diversion schedule. This finding excludes dependencies, future binaries, pool fees and settlement.
