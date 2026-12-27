# Publication checklist for v0.1.0-alpha.1

Every unchecked item blocks release. Native build, isolated offline parity, varied outputs and cancellation passed on one board; see [hardware evidence](RESULTS.md). MIT approval for original NovaNexus contributions is recorded; Common Foundry and FreeForgeMiner license texts are preserved. Remaining third-party rights checks, test subchecks, live credit, packaging and final publication authorization are pending.

- [ ] Obtain rights approval, pinned upstream comparisons, applicable licenses and verified public protocol and model references. Lock all build and Python dependencies.
- [ ] Use a new directory containing only the exact paths in FILES. Reject hidden extras, links, special files, generated configuration, logs, images, local metadata, secrets, addresses, identifiers and history. Review each link, name and text file. Verify SHA256SUMS against an independently trusted digest.
- [ ] Run a deterministic pattern scan and a private exact-identifier scan on all paths and contents. Run gitleaks in directory mode with redaction if available. Investigate every hit, including long digests. Never commit the private search inputs or raw results.
- [ ] Repeat CPU tests, reproduce the native build on an isolated board, review library dependencies and file metadata, pass offline device parity, cancellation, varied inputs, resource and shutdown fault tests. Validate the public installer and removal on a clean target.
- [ ] Confirm pin failure before hello, protocol identity, the unique payout flow and stale-share protections. Approve a bounded live acceptance test separately and verify credit before claiming support.
- [ ] Create a separate staged `NovaNexus-Miner-v0.1.0-alpha.1-linux-arm64.tar.gz` only after validation. Use explicit runtime paths and notices, no model, CUDA libraries, account files or build debris. Inspect ELF strings, symbols, debug sections, run paths, tar paths, owners and timestamps. Normalize owners and timestamps, unpack into a fresh directory, rescan, retest those bytes and generate the tarball SHA-256 sidecar.
- [ ] Review the final source and binary manifests independently. Only then create a fresh repository with a verified GitHub noreply commit identity, review staged names and contents, and obtain explicit publication authorization.

## Deterministic ARM64 staging after acceptance only

Use two new, private, empty directories for two independent staging attempts. Require approved source, dependency, ELF and build manifest hashes, identical accepted build output bytes and the same recorded GNU tar, gzip and coreutils versions. Set SOURCE to the verified absolute source root with accepted build outputs. Reject links, unlisted source entries, unsafe paths and any extra build artifacts before staging. This recipe bundles the exact allowlisted source and its notices alongside the two tested outputs. No model, personal configuration, libraries from the SDK or toolchain are bundled. Do not execute it until [acceptance](ACCEPTANCE.md) and rights review pass.

```bash
set -euo pipefail
set -C
umask 022
export LC_ALL=C TZ=UTC
unset TAR_OPTIONS GZIP
name=NovaNexus-Miner-v0.1.0-alpha.1-linux-arm64
mkdir "$name"
stage="$PWD/$name"
(
  cd "$SOURCE"
  sha256sum --strict -c SHA256SUMS
  sha256sum --strict -c build/SHA256SUMS
  while IFS= read -r file; do
    test -f "$file" && test ! -L "$file" || exit 1
    install -D -m 0644 -- "$file" "$stage/$file"
  done < FILES
  chmod 0755 "$stage/build.sh"
  install -D -m 0755 build/worker "$stage/build/worker"
  install -m 0644 build/validate-native.so "$stage/build/validate-native.so"
)
(
  cd "$stage"
  sha256sum build/worker build/validate-native.so > build/SHA256SUMS
  sha256sum --strict -c SHA256SUMS
  sha256sum --strict -c build/SHA256SUMS
)
tar --sort=name --format=gnu --mtime=@0 --owner=0 --group=0 --numeric-owner \
    -cf - "$name" | gzip -n -9 > "$name.tar.gz"
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
```

Compare both archives byte for byte. Verify the unpacked list equals FILES plus build/worker, build/validate-native.so and build/SHA256SUMS under the single named root. Reject links, traversal, extra metadata or unexpected modes. Recheck source and binary digests against independently approved records, rescan, and repeat device tests on the unpacked contents. Normalized packaging does not imply bit-reproducible compilation. Keep any result private until explicit release authorization.
