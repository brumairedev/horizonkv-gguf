# HorizonKV-GGUF (Windows 11 / CUDA 13.5)

> **EN** · [Version française ci-dessous](#-version-française)

We took the core ideas of [ashhart/HKV](https://github.com/ashhart/HKV) (MIT), **ported the CUDA build path to Windows**, and **rebuilt almost the entire runtime layer** as a standalone 3-tier OpenAI-compatible proxy for local GGUF models (`llama-server.exe` and `RustingStrata`).

Instead of crashing or crawling once a chat blows past your GPU's context window, `hkv_gguf` stores history as indexed NVMe blocks and pulls only the exact pieces the model actually needs.

On a single **RTX 3080 Ti (12 GB VRAM)**:
- **284,746 tokens in** (nearly **9×** a 32k context window) → **3,616 tokens sent to the model** (**78.7× compression**)
- **7.2 s** live answer from a real 27B model (`Qwen3.8-27B Swift`), exact code retrieved with **zero hallucinations**
- **500,250-token archive test**: **5/5 recall, all rank #1**, **83.0%** of blocks pruned before touching NVMe, **23–36 ms** search

---

## How it works

```mermaid
flowchart LR
    Client["OpenAI Client\n(OpenCode / curl / app)"] -->|POST /v1/chat/completions| Proxy["hkv_gguf.proxy\n(:8090/v1)"]
    Proxy --> CM["context_manager\n(single-system merge)"]
    CM --> Idx["qbox_index\n(.sbox pruning + BM25 rescue)"]
    Idx --> L4["l4_store (NVMe)\n.hkv.blk / .hkv.box / .hkv.sbox"]
    Proxy --> Pager["slot_pager\n(/slots save & restore)"]
    Proxy -->|Compressed prompt| Backend["llama-server.exe\n/ RustingStrata (:8080)"]
```

## What we built & rewrote

- **Full `hkv_gguf` proxy package (7 modules):** `proxy.py`, `context_manager.py`, `l4_store.py`, `qbox_index.py`, `slot_pager.py`, `tokenizer.py`, `__init__.py` — OpenAI-compatible HTTP/SSE server + `/hkv/stats` telemetry.
- **Windows CUDA 13.5 / MSVC fix** (`patches/hkv-windows-msvc.patch`): adds `-Xcompiler /Zc:preprocessor` so `flash_decode_int8.cu` compiles cleanly with MSVC `14.52` and CUDA `13.5.1`.
- **5 real bugs caught and fixed in live testing:**
  1. `qbox_index.py`: wired up `load_sbox_envelopes` / `load_box_envelopes` on `L4BlockStore` + rare exact-term rescue so IDs/ports/codes aren't dropped.
  2. `context_manager.py`: fixed signature mismatches with `QBoxHybridIndex`.
  3. `proxy.py`: properly passed `backend_url` and `sessions_dir` to `SlotKVPager`.
  4. `proxy.py`: fixed hanging SSE streams (`Connection: close` + `close_connection = True`).
  5. **Jinja template fix (Qwen3.8 / Gemma / Llama-3):** stopped injecting a second `system` message (which crashed strict templates) and merged retrieved memory cleanly into the single leading `system` prompt.

## Verified benchmarks (`RTX 3080 Ti 12 GB`)

| Test | Input | Output / Recall | Latency |
|---|---|---|---|
| Live 27B (`Qwen3.8-27B Swift`) | `284,746` tokens | `3,616` tokens (**`78.7×`** compression), exact answer | **`7.2 s`** |
| 500k archive (`benchmarks/test_hkv_gguf.py`) | `500,250` tokens (`750` blocks) | **`5/5`** recall (all `rank=1`), **`83.0%`** pruned | **`23–36 ms`** search |
| Cold session resume | Compressed NVMe payload | `0.21×` size (`~5×` smaller), binary-safe (`0x1A`) | **`12.8 ms`** |
| Native `/slots` save/restore | `llama-server.exe` | Supported | — |

Raw hardware receipt: [`benchmarks/rtx3080ti_hkv_610k_receipt.json`](benchmarks/rtx3080ti_hkv_610k_receipt.json).

## Quick start (Windows 11)

```powershell
# 1. Install minimal deps
pip install -r requirements.txt

# 2. Run the 500k recall stress test (no GPU server needed)
python benchmarks/test_hkv_gguf.py

# 3. Start your GGUF backend on :8080 (llama-server.exe / RustingStrata), then:
scripts\start_proxy.bat
# Proxy:     http://127.0.0.1:8090/v1
# Telemetry: http://127.0.0.1:8090/hkv/stats
```

To apply the Windows MSVC/CUDA patch to an upstream `HKV` checkout:
```powershell
git -C path\to\HKV apply path\to\patches\hkv-windows-msvc.patch
```

## Credits & License

Built on concepts from **[ashhart/HKV](https://github.com/ashhart/HKV)** (MIT License, © 2026 Ash Hart). This repository contains our independent `hkv_gguf` proxy rewrite, benchmarks, and Windows build patch under the [MIT License](LICENSE).

---

# 🇫🇷 Version française

Nous sommes partis des idées de [ashhart/HKV](https://github.com/ashhart/HKV) (licence MIT) pour **porter la compilation CUDA sous Windows** et **réécrire quasi toute la couche d'exécution** en un proxy 3 niveaux compatible OpenAI pour n'importe quel modèle GGUF local (`llama-server.exe` et `RustingStrata`).

Au lieu de saturer la fenêtre de contexte du GPU ou de planter sur des conversations longues, `hkv_gguf` indexe l'historique sur NVMe et n'injecte que les blocs réellement pertinents.

Sur une seule **RTX 3080 Ti (12 Go de VRAM)** :
- **284 746 tokens en entrée** (près de **9×** une fenêtre de 32k) → **3 616 tokens envoyés au modèle** (**compression 78,7×**)
- **7,2 s** pour une vraie réponse d'un modèle 27B (`Qwen3.8-27B Swift`), code exact retrouvé sans hallucination
- **Stress-test sur archive de 500 250 tokens** : **rappel 5/5 (tous `rank #1`)**, **83,0 %** des blocs élagués avant lecture NVMe, recherche en **23–36 ms**

### Ce que nous avons conçu et amélioré

- **Package `hkv_gguf` complet (7 modules)** : serveur HTTP/SSE compatible OpenAI, télémétrie `/hkv/stats`, indexation hybride `.sbox`/BM25 et pagination de slots KV.
- **Correctif CUDA 13.5 / MSVC sous Windows** (`patches/hkv-windows-msvc.patch`) : ajout de `-Xcompiler /Zc:preprocessor` pour compiler `flash_decode_int8.cu` avec MSVC `14.52`.
- **5 bugs critiques corrigés en conditions réelles** : API `L4BlockStore` + sauvegarde des termes rares, signatures `QBoxHybridIndex`, câblage de `SlotKVPager`, fermeture propre des flux SSE (`Connection: close`), et fusion en **un seul message `system`** pour les templates Jinja stricts (`Qwen3.8` / `Gemma` / `Llama-3`).

### Démarrage rapide

```powershell
pip install -r requirements.txt
python benchmarks/test_hkv_gguf.py
scripts\start_proxy.bat
```

### Crédits & Licence

Inspiré des travaux open-source **[ashhart/HKV](https://github.com/ashhart/HKV)** (MIT, © 2026 Ash Hart). Ce dépôt contient notre réécriture `hkv_gguf`, nos benchmarks reproductibles et le patch Windows sous [licence MIT](LICENSE).
