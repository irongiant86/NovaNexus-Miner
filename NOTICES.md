# Attribution and licensing

**Distribution remains blocked pending remaining rights checks.** The authorized NovaNexus contributions are offered under the [MIT license](LICENSE). Third-party work retains its own copyrights and terms; this grant does not cover unidentified third-party material.

## Common Foundry

Copyright (c) 2026 CommonFoundry contributors. Retain the complete [MIT license](licenses/CommonFoundry-MIT.txt) and [upstream third-party notices](licenses/CommonFoundry-third-party.md). The latter describe upstream packages and include FreeForgeMiner, NVIDIA and other attributions. Their references to LICENSE mean the Common Foundry license. Their description of shipped libraries does not describe this source tree.

Source comparisons below refer to Common Foundry v1.0.30, commit `f187ffdc04a45f30448a3cdb2a29abf5823a4172`. Corresponding functionality alone cannot establish authorship or a direct translation.

| Included material | Upstream file and relationship |
| --- | --- |
| data/vectors.json | Exact copy of `crates/cmfd-consensus/data/forgematrix_v4_execution_vectors_v1.json` under upstream MIT |
| data/model.json and pins.py | Release and only pool-miner entry extracted from `packaging/production-v4-pool/shared/V4-INPUT-CHUNKS.json`. Public commitments from the adjacent `FORGEMATRIX-V4-FIXED-ARTIFACT-RECORD-V1.json`, vectors and `docs/compact-proof-testnet/MAINNET-FORK-IDENTITY-67535.json`. See [checksums](MODEL.md). No rights to redistribute a bank are asserted |
| consensus_fast.py and controller.py | `crates/cmfd-consensus/src/forgematrix_v4_execution.rs` lines 391–478 and 1449–1574 describe coefficient ordering, final digest encoding and vector expansion. Local Python implements the domains, serialization and batched pipeline. Imported challenge, work and mask derivation definitions are absent from this excerpt |
| validate.c | Local little-endian length and canonical-field check corresponding to `forgematrix_v4_final_activation_digest_from_le_bytes` in the same Rust file, lines 413–437. The Python wrapper performs hashing |
| pool_protocol.py and controller.py | `docs/mainnet-pool-protocol.md` and `crates/cmfd-node/src/pool.rs` lines 58–63, 645–662, 849–856, 1058–1103, 7423–7506, 7679–7764 and 7937–8030. Local v2 framing, pinned TLS, address-only hello, nonce origin, job handoff, results and cancellation |
| reference.cu and candidate.cu | The Rust execution file lines 9–10 and 490–780 describe the centered matrix product, masks and cube. The local reference contains hybrid caching, packed panels, Fold24 and XPanels. [CTA patch](candidate.patch) adds cyclic tile ordering and paired K iterator offsets. No upstream CUDA source is present in the comparison set |

Confirm the history and grants for both CUDA sources, tests, native validator, controller, consensus and pool modules, thermal monitor and packaging. Check any lineage through the upstream replay kernels, especially `tools/production-v4-prover/cuda/fused_limb_layer.cuh`, `wide_limb_layer.cuh` and `koala_four_limb_replay.cu` and the FreeForgeMiner commits identified in the preserved notices. Both cited FreeForgeMiner revisions contain the identical [MIT license](licenses/FreeForgeMiner-MIT.txt), preserved verbatim here. Its LICENSE-CommonFoundry reference corresponds to the preserved Common Foundry MIT license. The specific upstream license terms are verified; the complete local derivation chain remains to be reviewed.

## External dependencies

* Apply the [BSD-3-Clause notice](licenses/CUTLASS.txt) for NVIDIA CUTLASS v3.8.0 in source and binary distributions. This build pin differs from the optional v3.9.2 backend described in the upstream notices. No headers are bundled.
* CUDA headers include cuBLAS declarations. Preserve the [OpenAI GEMM MIT notice](licenses/cuBLAS-OpenAI-GEMM-MIT.txt) from CUDA 12.6 third-party section 18 for that component. No cuBLAS routine call was identified. Review the CUDA agreement, generated device code, runtime linkage and actual dependencies before redistribution. CUDA libraries are external.
* The external blake3 1.0.10 package reports CC0-1.0 OR Apache-2.0. Check the authenticated wheel, typing-extensions and transitive notices separately. No wheels are included.
