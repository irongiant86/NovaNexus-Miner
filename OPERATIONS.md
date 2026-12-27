# Native build and operation

These instructions are for future authorized validation on an isolated board. No install step starts mining.

## Reproduce the build inputs

Target Jetson Orin Nano 8 GB Super in the JetPack 6 family, L4T R36.4.7, Ubuntu 22.04.5 aarch64. The precise JetPack metapackage version is unconfirmed. Use CUDA SDK 12.6.11 with nvcc and runtime 12.6.68, GCC/G++ 11.4.0, glibc 2.35, CPython 3.10.12 with TLS 1.3, Bash, GNU coreutils, systemd with cgroup v2, Jetson tegrastats and nvme-cli 1.16 with Kelvin SMART JSON. Check actual device permissions and cooling. No claim is made for other releases or hardware.

Use the official NVIDIA CUTLASS v3.8.0 checkout at `afa1772203677c5118fcd82537a9c8fefbcc7008` from `https://github.com/NVIDIA/cutlass`. Verify its origin and commit independently. The build hashes the entire include tree against `b0ca3e8cc21bc768163445c3713dffad06362a40` without using Git or a network. Keep the tree immutable.

Use a dedicated trusted Python environment. `requirements.txt` pins the baseline blake3 1.0.10 CPython 3.10 manylinux aarch64 wheel by recorded SHA-256. Its metadata requires typing-extensions >=4.6.0 on Python 3.10. A proposed reproducible companion is typing-extensions 4.12.2. Authenticate and lock that wheel separately before installation. Its hash and the original wheel download are unverified here. Until both wheels and all transitive requirements have authenticated hashes, stop before installation. Use a vetted offline wheelhouse and no source builds. The blake3 pin alone is not a full resolver lock. In a separate staging directory, add the authenticated typing-extensions pin and wheel hash to a copy of requirements.txt named runtime.lock. With the dedicated interpreter selected, install only those verified wheels using `"$PYTHON" -I -m pip --isolated --disable-pip-version-check install --no-index --only-binary=:all: --require-hashes --find-links "$WHEELHOUSE" -r runtime.lock`.

Build unprivileged from a fresh verified copy, with no active workloads and a clean compiler environment. Set `CUTLASS_DIR` to the absolute checkout root and `CUDA_HOME` to CUDA 12.6. Ensure the shared CUDA runtime is available via the system loader. Check free memory throughout and stop on pressure. Run

```sh
env -i PATH=/usr/bin:/bin LC_ALL=C CUTLASS_DIR="$CUTLASS_DIR" CUDA_HOME="$CUDA_HOME" ./build.sh
sha256sum -c build/SHA256SUMS
```

The recipe fixes SM87, C++17, O3, one nvcc thread, weight panels, Folded, Fold24, XPanels, cyclic CTA ordering, five stages, 70 cache chunks, startup guards and profiling off. It builds the little-endian CPU validator and links the worker with shared cudart to keep CUDA libraries external. This link choice differs from the observed production dependency list. A bit-identical executable is not promised. Inspect ELF architecture, dependencies, RPATH, strings and debug metadata before packaging. The script creates only a new private build directory and does no installation or service management. An interrupted or failed build may leave partial files there. After all processes exit, discard the failed build directory in that disposable workspace and start with a fresh verified copy. Keep the environment free of signing material and private paths. Do not enable shell tracing.

## Install into an unused prefix

1. Choose a versioned absolute prefix outside home directories. Do not overwrite another installation. An administrator should inspect and install the verified runtime files, notices and docs there as root-owned, read-only to a dedicated non-root service account. Preserve the relative paths of data/vectors.json, data/model.json, licenses/, tests/accept_device.py for acceptance, launch.py, settings.py, pins.py, controller.py, pool_protocol.py, consensus_fast.py, thermal.py and the two build outputs at their relative paths. Worker mode 0755, directories 0755, other runtime files 0644. The Python environment and all ancestors of privileged scripts must be administrator-controlled.
2. Provide an empty account-owned mode 0700 scratch directory on a directly attached, cooled NVMe partition supporting O_DIRECT with at least 7 GiB free. Use a separate immutable model path. Keep the device controller path (of the form `/dev/nvmeN` with N numeric) in root-owned `/etc/nn-miner/device`, mode 0644. Verify the partition mapping in sysfs. The launcher rejects mismatched scratch storage. Never grant the miner raw disk access.
3. Copy config.example.json outside the source and installation into a private directory. Use a regular mode 0600 file owned by the miner account. Use a private account-owned directory, mode 0700. Replace every field. Use absolute paths to the installed model and private scratch, and set the following values.

   * `worker` is an anonymous 1–32 byte label using letters, digits, dot, underscore or hyphen.
   * `pool_host` is the independently verified public numeric IPv4 or IPv6 address without URL syntax or brackets. `pool_port` is an integer from 1 to 65535.
   * `certificate_sha256` is the 64-hex SHA-256 of the exact full DER leaf supplied by the pool through an independently authenticated channel. Never trust a first connection or silently refresh a rotated pin. Syntax checks cannot authenticate a pin.
   * `parameter_set` requires the authenticated public digest described in [model and protocol inputs](MODEL.md). The network ID and fingerprint are fixed.
   * `payout` is **your own 32-byte x-only secp256k1 public key in 64 hex characters**. Verify the decoded public key against your wallet. A syntactically valid wrong address can lose funds. Never supply seeds, signing keys or passwords. The protocol sends the configured payout with an empty payout signature and checks accepted-share payout echoes. This does not verify settlement.
4. As that account, run `"$PYTHON" -I -B "$PREFIX/launch.py" check "$CONFIG"` with absolute paths. This CPU-only step loads the native validator, checks identity, eight challenge/work bindings, nonce origin and the complete model. Any failure blocks startup. Use non-writable parent directories for model, vectors and code.
5. Review the two unit templates on the spare only. The SMART unit runs as root and can stop the named miner. A conflict can stop another unit. Require an unused controller mapping path, unused service names and no competing workloads. Substitute absolute, whitespace-free local values for @PREFIX@, @PYTHON@, @CONFIG@, @SCRATCH@ and @MODEL@, the unprivileged @ACCOUNT@ and @GROUP@, and actual mutually exclusive unit names in @CONFLICTS@. Do not leave placeholders. Review all conflicts with the operator and stop competing work separately before any start. Unit names must be `nn-miner.service` and `nn-thermal.service`. Stage only on a test system with neither name in use. Review with systemd-analyze verify before administrator installation under `/etc/systemd/system` and daemon reload. No automatic enablement, clock changes or restart loops are provided.

## Isolated parity and later live gate

Use the approved time limits in [offline acceptance](ACCEPTANCE.md). Keep the board disconnected, retain PrivateNetwork and IPAddressDeny, and start only the miner unit for the supervised parity test. The bound guard checks SMART before startup and every three seconds. Sensor 1 must be below 353 K at startup and below 357 K while running, composite below 353 K. Missing readings, warnings or media errors stop operation. Preserve the 5 GiB memory limit and zero swap. The controller stops on missing or stale tegrastats or monitored temperatures at or above 82 °C. The worker adapts its cache and aborts below 900 MiB available RAM.

Require eight individual vector matches, the 8/8 marker, a clean exit and watchdog shutdown. Parity exits before constructing a pool. Complete the [bounded test plan](ACCEPTANCE.md) including cancellation and all guard checks. Template behavior and hardware permissions remain untested.

Only after acceptance and explicit live authorization, an administrator can change the unit's `parity` argument to `mine`, remove its two network isolation directives and restrict outbound connectivity to the verified pool. Review the resulting unit before reload and manual start. The controller uses TLS 1.3 with exact leaf pin authentication in place of CA and hostname matching. A failed pin prevents hello. Do not add a fallback. Monitor the first accepted share and confirm credit independently.

## Stop and remove

Stop the miner unit and verify all child processes and the bound guard have exited. If any remain, isolate the board and investigate before touching scratch. Remove only the two installed unit files after comparing them with the installation record, then reload the service manager. Remove only the dedicated version prefix, its private Python environment if unshared, and verified leftover temporary files in its own scratch directory. Handle config and device mapping separately. Keep the verified model if shared. Leave system CUDA, Jetson packages and unrelated services intact.
