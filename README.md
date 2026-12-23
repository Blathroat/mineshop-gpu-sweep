# mineshop screen-word GPU sweep (reproducible package)

Independent runnable copy of the bounded mineshop search model. It scans the **99 remaining words** of the current 103 on-screen-word matrix from an existing four-row checkpoint.

## What is included

- `scripts/search_mineshop_screen_words_gpu.py` — CUDA/NVRTC scanner (Linux CUDA path and automatic compute capability added; scan logic unchanged).
- `vendor/bip39_passphrase_engine.cu` — upstream pinned CUDA source, SHA-256 `e4315f999ea4bf7a0e1512850a4c9f2ac849f94a04a89f37deb7ed9396199157`.
- `data/reading-order-pool.json`, `data/video-onscreen-words.json` — candidate pools.
- `data/bip39/english.txt` — BIP39 English list with Windows CRLF normalized by Python `split()`.
- `state/sweep.tsv` — four completed `no_match` rows: `able`, `about`, `access`, `actual`.

No credential or token is included. This is public puzzle data and code only.

## Run on an NVIDIA CUDA Notebook

Use Python 3.10–3.12 and an NVIDIA GPU with CUDA 12/13. In the Notebook terminal, from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/search_mineshop_screen_words_gpu.py --benchmark-seconds 30
```

The benchmark is read-only relative to the log: it repeatedly runs batches on completed word `able` (known `no_match`) and prints arrangement and checksum-valid derivation rates. It does **not** resume the real scan.

After checking the benchmark, resume the real scan:

```bash
python -u scripts/search_mineshop_screen_words_gpu.py
```

It appends completed words to `state/sweep.tsv`, updates `state/manifest.json`, and prints progress every 30 seconds. The model enumerates 348,228,000 arrangements per screen word. A hit writes the mnemonic to `mineshop-screen-word-hit.txt` and the script exits.

## Scope (important)

Fixed anchors `dutch@1`, `fog@5`, `parrot@12`; `fiber` and `fork` required; fixed `fog` branch; default path `m/44'/60'/0'/0/0`; exactly one new on-screen word as the added video-side floater per phrase; RO1 relative order retained. It does **not** cover `cloud`, other derivation paths, two or more added screen words, other placement of added words, or the caption-only list.

The four completed words are prior run state, not proof about the puzzle. A full run that is negative only closes this specific model; it is not a global elimination. If output shows `hit` or `confirmed target match stored`, stop and independently verify the phrase with BIP39 checksum + ETH address derivation before reporting solved.

## Checkpoint safety

`state/sweep.tsv` is authoritative. The scanner only appends a row after a whole word finishes; no intra-word checkpoint exists. Keep the terminal/Notebook active. On shared/free infrastructure check the provider's current quota and usage rules.

## Upstream reference

Pinned commit `14d7f778a800746599d45180ba4b1e41a347f42e` of `floflo777/open-crypto-puzzles`; CUDA engine MIT licensed in that repository.
