# Release criteria for v0.9.0

## Gate A: source-only development release

The source preview is intended for expert inspection and independent reproduction, not routine live deployment. A real accepted share is not required for an honestly labeled source preview. No precompiled binaries, model bank, third-party runtime libraries, private configuration or raw logs are included.

- Verify rights for the included source and retain all applicable license texts and attribution. Original NovaNexus MIT authorization and the known Common Foundry and FreeForgeMiner terms are recorded. Resolve any identified unattributed material before publication.
- Verify pinned model, protocol, CUTLASS and Python dependency references.
- Use only the exact paths in FILES. Reject unlisted files, hidden extras, symlinks, credentials, private paths, identifiers, raw logs, binaries and private history.
- Repeat deterministic privacy scans, checksum and CPU tests. Review the entire proposed public commit history and verify the neutral GitHub commit identity before changing visibility.
- Record the actual offline and short live evidence, with limitations prominently shown in README and RESULTS. Do not claim accepted real shares or payout credit.
- Obtain explicit approval of the final public source contents and verify the separate recovery archive remains private.

## Gate B: accepted live and binary release

The following additional gates remain open. No release binary or production support claim may be made until they pass.

- Complete remaining resource, storage, shutdown and protocol fault integration checks, including clean installation and removal on a suitable target.
- Complete a separately approved bounded live test with a real accepted share, matching payout echo and independently verified credit. Do not relax thermal or memory safeguards to obtain a share.
- Review binary redistribution rights, ELF metadata and actual dependencies. Stage a normalized binary archive from the accepted build only, rescan, unpack and retest its exact bytes. Obtain explicit approval before publication of those binary assets.

## Deterministic ARM64 staging after acceptance only

Use two new, private, empty directories for two independent staging attempts. Require approved source, dependency, ELF and build manifest hashes, identical accepted build output bytes and the same recorded GNU tar, gzip and coreutils versions. Set SOURCE to the verified absolute source root with accepted build outputs. Reject links, unlisted source entries, unsafe paths and any extra build artifacts before staging. This recipe bundles the exact allowlisted source and its notices alongside the two tested outputs. No model, personal configuration, libraries from the SDK or toolchain are bundled. Do not execute it until [acceptance](ACCEPTANCE.md) and rights review pass.

```bash
set -euo pipefail
set -C
umask 022
export LC_ALL=C TZ=UTC
unset TAR_OPTIONS GZIP
name=NovaNexus-Miner-v0.9.0-linux-arm64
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
