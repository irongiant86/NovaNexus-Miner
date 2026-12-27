# Public inputs for ForgeMatrix V4

[Common Foundry attribution](NOTICES.md) applies to both files under data. The source pin is v1.0.30, commit `f187ffdc04a45f30448a3cdb2a29abf5823a4172`. Its model release is **v0.1.0-rc.1**. The RCNet file inventory provides additional file checksums only. Never take the mainnet identity from RCNet.

| Artifact | SHA-256 |
| --- | --- |
| Upstream V4-INPUT-CHUNKS.json | `740ae04f9ebd50bd282da4e8e0591173e365ec5ec5fa54db35779647fc2bf46f` |
| [Model-only extract](data/model.json) | `a00f25cbd9bb33f1780d0b7979dfdf042a122f559eca5d3b166c342e3dc381db` |
| Upstream FORGEMATRIX-V4-FIXED-ARTIFACT-RECORD-V1.json, 6,973 bytes | `ea218831aa567e486426ded77c84a5752a817329c496e3557c6d43577f0afe79` |
| [Unmodified execution vectors](data/vectors.json), 5,665 bytes | `822627f1a48599cf7cc119438152a93dba12431415825a540aaabbc98d8dcfd9` |
| MODEL-V2.bank, 6,442,975,416 bytes | `5f9b213c3bda51b74e4ebabb26607b67385d613aa8d99af915a48ab063e17d4e` |

## Data-only staging for later authorized use

Confirm the publisher's release, data terms, base path and four names independently. The upstream model guide names the download domain. Availability has not been tested. Stop if anything differs. No miner download, prover codewords, trees, scripts from the server, or credentials are required.

Use an unprivileged account in a **new empty private directory**, outside source, installation and scratch. Allow at least 14 GiB free with a storage quota. Set SOURCE to the absolute verified source root. The following Bash procedure uses the sole pool-miner entry. Keep TLS certificate checks on, including for redirects. curl ignores personal startup files. On failure discard only this staging directory after inspection. Never reuse partial files.

```bash
set -euo pipefail
umask 077
set -C
base=https://downloads.commonfoundry.ai/v0.1.0-rc.1
manifest="$SOURCE/data/model.json"
test "$(sha256sum < "$manifest" | cut -d' ' -f1)" = a00f25cbd9bb33f1780d0b7979dfdf042a122f559eca5d3b166c342e3dc381db
python3 -I -B - "$manifest" > parts.sha256 <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    for part in json.load(f)["model"]["parts"]:
        print(part["sha256"], part["name"], sep="  ")
PY
for file in V4-MODEL-V2.bank.part{01..04}; do
  curl -q --fail --show-error --silent --location --max-redirs 3 \
    --proto '=https' --proto-redir '=https' --max-filesize 1610743854 \
    --connect-timeout 20 --max-time 7200 "$base/$file" > "$file"
  test "$(stat -c %s "$file")" = 1610743854
done
sha256sum --strict -c parts.sha256
cat V4-MODEL-V2.bank.part{01..04} > MODEL-V2.bank
test "$(stat -c %s MODEL-V2.bank)" = 6442975416
echo '5f9b213c3bda51b74e4ebabb26607b67385d613aa8d99af915a48ab063e17d4e  MODEL-V2.bank' | sha256sum --strict -c -
chmod 0400 MODEL-V2.bank
```

Have the administrator install the verified bank separately as a regular file owned by root, mode 0440 with the miner group, in a directory the service cannot modify. Recheck the installed bytes. Keep the whole path immutable during use. The launcher checks SHA-256, the 184-byte header using BLAKE3 derive-key context `CMFD/FORGEMATRIX/V2/MANIFEST`, and ordinary BLAKE3 of the remaining 524,288 + 384 × 4,096² bytes against both header bytes [56,88) and the fixed record's raw root. The worker creates its own temporary, unlinked direct-I/O file in scratch. Never point it at the input bank for scratch.

## Mainnet identity and verified work parameter

[pins.py](pins.py) contains the network ID, manifest digest, and post-height-67,535 consensus fingerprint from the pinned fork identity. The fork binds fixed record digest `2efd2c4244bbd7808547b85266987544233fbe339f445135b07843aa8893d45e`. Use only that identity for this candidate. Confirm it remains active before considering live use.

The V4 v1 work-binding proof-system digest is `e849e3bfc83f8f8dd0f1fc1100879417718ba2bffb92af5cd649b61c720675a3`, verified in the [pinned core specification](https://github.com/Common-Foundry-1/CommonFoundry/blob/f187ffdc04a45f30448a3cdb2a29abf5823a4172/docs/consensus/production-v4-core-spec-v1.md) and [Rust challenge/work implementation](https://github.com/Common-Foundry-1/CommonFoundry/blob/f187ffdc04a45f30448a3cdb2a29abf5823a4172/crates/cmfd-consensus/src/forgematrix_v4.rs). This value remains the work-binding parameter; it is not the post-fork chain-proof digest. The example configuration includes this public constant. SHA-256 of the concatenation of the raw parameter set, model manifest digest, network ID and fingerprint must equal `pins.IDENTITY`. Never alter a commitment to fit an input.

Six original blocks and the nonce and timestamp variants bind the controller's challenge and work encodings. With verified dependencies and configuration, run `"$PYTHON" -I -B tests/test_vectors.py "$CONFIG"` for all eight cryptographic bindings. It uses supplied final digests. Only [offline device acceptance](ACCEPTANCE.md) recomputes the activations.
