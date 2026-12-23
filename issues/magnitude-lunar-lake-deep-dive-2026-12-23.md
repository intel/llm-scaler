# Magnitude on the Claw 8 (Lunar Lake): a closer look (2026-12-23)

Nothing was run. Everything below comes from reading Magnitude's source at commit 8b66338 (repository HEAD, 16 unreleased changes past release 0.3.50), its issues, and two Mesa branches. Issue comments were mostly read as condensed summaries.

Number labels: **LL-W** / **LL-L** = measured on Lunar Lake-class hardware under Windows / Linux; **Elsewhere** = measured on other hardware; **Maker** = maker claim; **est.** = estimate.

## 1. Short answer

- **Not on current evidence.** [confirmed] No measurement shows Magnitude beating llama.cpp Vulkan on any Intel integrated GPU, and no fully loaded speed exists for an Arc 140V on any OS. The "specialised engines do better" belief has support on Apple, NVIDIA and AMD hardware, and none on this chip.
- **The ~7 tok/s figure was unfair to it, but it is what defaults produce.** [corrected] It came from a streamed load with 6-8 GB free. Both 30-32 GB Intel machines on record landed in that mode at an automatic 128K context, so an unpinned first try would most likely stream (est. 80%) at roughly 3-8 tok/s.
- **A careful first try (est., one skeptic's judgement):**
  - about 35% chance of no usable full-load run that evening;
  - if loaded, plain generation around 10 tok/s (range 5-20) and prompt reading around 60 tok/s (range 15-250);
  - about 12% chance of beating a current llama.cpp on plain generation, and about 5% on prompt reading.
- **Prompt reading is the likely failure**, and it matters most for agentic coding. The paused vLLM reads prompts at 750-1000 tok/s (owner's measurement). No Magnitude figure on Intel is above about 38 tok/s (Elsewhere).
- **Rank: third, below inferzero and llama.cpp.** inferzero has measurements on the same chip and the same file; Magnitude has none.
- **The server side is fine.** It installs without root, is Apache-2.0, and serves the owner's existing GGUF. A time-boxed test is harmless and would be the first public full-load result on this chip.

## 2. What Magnitude is and why it can be faster

Magnitude has its own kernel language and compiler ("Seismic"). On this machine it uses the Vulkan back end; no SYCL, OpenVINO or NPU path was found. [confirmed] Its advertised advantage comes from four things:

- **Per-machine tuning.** On first load it times hand-written kernel variants on the GPU and keeps the fastest. The budget is a fixed 60 seconds (`inference/engine/executor/src/native/tuning/mod.rs:386`). [confirmed]
- **Speculative decoding.** Drafted tokens are verified in one pass that reads the weights once. For Qwen3.6 the drafter is either a separate DFlash file (the catalogue default) or the built-in MTP heads.
- **Compressed KV cache.** The default is 8-bit keys and 4-bit values (lossy); llama.cpp's default is 16-bit. Models whose attention keeps a dense store default to dense. Which case this model falls in was not checked. [corrected]
- **Expert streaming** from SSD for models larger than memory, plus prefix checkpoints for multi-turn agents.

| Design choice | Effect on an 8-core shared-memory iGPU (est. from code) |
|---|---|
| Drafting with shared-read verification | Helps, and is the main reason to test. llama.cpp, vLLM and inferzero also have MTP for this model. |
| Compressed KV, weights kept at GGUF width | Helps memory a little. |
| Prefix checkpoints | Helps agent loops if memory allows; they compete with experts for RAM. |
| 60-second tuning | Small gain at best. Compiles count inside the 60 s, so slow Intel compiles leave untuned defaults that are stored and reused. No shipped command re-runs the search. [corrected] |
| 32-wide subgroups, assumed 16 compute units | Probably hurts. The 140V has 8 Xe cores. One researcher read llama.cpp as using 16-wide subgroups and Xe2-specific settings; no skeptic checked that. [unverified] |
| Matrix (XMX) path | Probably off, so long prompts suffer. See section 3. |
| Expert streaming | Hurts. There is no separate RAM tier here, and each miss forces Vulkan to end and resubmit its work. |

The makers' own profiling shows Vulkan reaching 38-53% of the hardware bandwidth limit on an RTX 3090, against about 90% for Metal on an M4 Pro (Maker, `inference/docs/kernels/decode-floors.md`). Intel was not measured.

## 3. Intel integrated graphics

**What the code does for this chip.** [confirmed] Lunar Lake takes a generic Vulkan 1.3 path. There is no Intel, Xe2 or Lunar Lake branch, and no exclusion on Linux (`inference/seismic/backends/vulkan/src/device_info.rs:318, 892-901`). A recorded Lunar Lake memory layout exists as a planner test fixture, but it is recorded data and not a run on real hardware.

**Matrix units.** [corrected] Magnitude accepts exactly one cooperative-matrix shape: 16x16x16, 16-bit float, under a forced 32-lane subgroup, plus a numerical probe.

- Mesa 26.3.3 offers only 8 rows on Xe2. Mesa main (27.0-devel) adds 16 rows.
- A newer Mesa is not a safe bet. Magnitude's own source records that Arrow Lake under Mesa already advertised the shape and failed the probe (`inference/seismic/lang/src/device.rs:698-703`).
- A `vulkaninfo` check is therefore necessary but not sufficient. Only Magnitude's own output after its probes shows whether the path is on.

**Memory budget.** [unverified as a whole; mechanics confirmed]

- The ~7 tok/s Windows user had 6.2-7.8 GB free at load. The budget is live free memory plus clean cache, never swap. It is not a fixed cap.
- No option forces a full load. `magnitude memory set` can only lower the budget.
- A near miss is silently planned as streamed (`inference/engine/executor/src/planning/execution_plan.rs:906-913`). The load succeeds and looks normal.
- On Linux the recorded Lunar Lake heap is 24.87 GB (23.2 GiB). The 17.7 GB file probably needs 20-21 GiB free (est.), against the owner's ~21 GiB ceiling. That is likely but tight, and excludes a drafter.
- On Windows the recorded 140V heap is 19.28 GB, so this file probably cannot load whole there (est.). Test on Nobara.

**To get a full load:** stop everything else, pin context to `32k`, set the drafter to `none`, and read the placement line in the log (section 7).

**Known Intel issues.**

| Issue | Hardware, OS | Status |
|---|---|---|
| #206 first-load out of memory | Lunar Lake 16 GB, Linux | Closed as fixed in 0.3.15; nobody confirmed. No successful Lunar Lake Linux load is on record. |
| #676 crash on ~300-token prompts | Arc 140V, Windows | Fixed in 0.3.39; reporter confirmed on 0.3.45 (streamed mode only). |
| #428 streamed-load abort | Panther Lake, Linux | Closed, unconfirmed. |
| #356 slow decode and prefill | Arrow Lake, Linux | Open; no Intel retest since 0.3.14. |
| #693 device lost | Arc A770, Linux | Open; still failing on 0.3.49. |
| #724 GPU hang | Meteor Lake, Linux | Open. |
| #834 compile hang | Iris Xe, Linux | Open; reported on 0.3.50 today. |

## 4. Evidence table

| Engine | Hardware, OS | Model and mode | Result | Label |
|---|---|---|---|---|
| llama.cpp Vulkan | Owner's Claw | Predecessor model, March | 13.3 tok/s | Owner's anchor |
| llama.cpp Vulkan | Arc 130V, Linux | Same UD-IQ4_XS file | 21.6 tok/s (depth not checked) | LL-L |
| llama.cpp | Arc 140V, Windows | Qwen4 3-bit, MTP | 29.0 tok/s | LL-W |
| llama.cpp Vulkan | Arrow Lake 140T, Linux | Qwen4-35B-A3B | ~213 tok/s on 512-token prompts | Elsewhere |
| vLLM XPU (paused) | Owner's Claw | Qwen3.6-35B-A3B | 19 plain, 27.7 MTP; prompts 750-1000 tok/s | Owner's anchor |
| inferzero | 258V, Windows | Same UD-IQ4_XS file | 30.8-32.1 plain; 43.5-45.6 MTP; 32K prompts at 958-969 tok/s | LL-W |
| inferzero | 258V, Fedora 45 | Qwen4 UD-IQ4_XS, precise | 25.4 tok/s; 4K prompts ~140-145 tok/s (later 195-222) | LL-L |
| inferzero | 140V, Linux | Precise with MTP | 32.8-33.1 tok/s | Maker's results page; cited comment not read |
| Magnitude 0.3.20 | 268V, Windows | UD-Q2_K_XL, streamed | 1.84 tok/s | LL-W |
| Magnitude 0.3.38 | 268V, Windows | Same, drafter off | 7.65 tok/s | LL-W |
| Magnitude 0.3.45 | 268V, Windows | Same, 6.2-7.8 GB free | ~7 tok/s; 314 tokens read in ~25 s (~12.6 tok/s) | LL-W |
| Magnitude 0.2.9 | 226V, 16 GB, Linux | 1.8 GB model | Never loaded (4 of 4 killed) | LL-L |
| Magnitude 0.3.14 | Arrow Lake 285H, Linux | Qwen3.5-35B-A3B Q4_K_M | 5.5 tok/s; Ollama 30-36 | Elsewhere |
| Magnitude 0.3.14 | Same | Qwen3.5-4B | 5.9 tok/s (Ollama 21.3); prompts ~18 tok/s (Ollama ~303) | Elsewhere |
| Magnitude 0.3.8, CPU fallback | Same | 35B | 12.5 tok/s | Elsewhere |
| Magnitude 0.3.8-0.3.10 | Arc Pro B70 (discrete Xe2), Linux | Dense 27B Q4 | 17.2 tok/s; prompts ~21 tok/s, ~38 on Mesa 26.3.1 | Elsewhere |
| Magnitude 0.3.28 | Radeon 780M, 96 GB, Linux | Qwen3.6-35B-A3B Q4_K, MTP | 35.0 tok/s | Elsewhere (AMD) |
| Magnitude 0.3.40 | Radeon 780M, 31 GB, Linux | Qwen4 35B-A3B, resident at 32K | 24 tok/s | Elsewhere (AMD) |
| Magnitude vs Ollama | M4 Pro, DGX Spark | 11-model average, with drafting | 1.32-1.34x prefill, 2.17-2.19x decode | Maker |

Reading notes:

- [corrected] The Arrow Lake result is real but a weak forecast. It is 36 releases old, on a different GPU design, and compared with Ollama on an unstated back end. Its CPU fallback beating its own GPU path points to per-dispatch overhead on Intel.
- [corrected] The 780M "+35% over llama.cpp" is one sentence with no llama.cpp number and no word on whether llama.cpp used MTP. It should not be quoted as a benchmark, and AMD has the matrix shape Intel lacks.
- [corrected] The inferzero 43-46 tok/s MTP figure exists, in inferzero issue #60.

## 5. Using it for the owner's jobs

**Install and pinning on Nobara.** [confirmed]

- Use the CLI-only route: `curl -fsSL https://magnitude.dev/install.sh | sh -s -- --version 0.3.50`. It needs no root or desktop and installs under `~/.magnitude` (glibc 2.34 or later).
- The script is in the repository at `packages/release/resources/install.sh`, so it can be read first. The engine is a further download at first start.
- Updates install themselves unless pinned: `magnitude update pin`, or `"autoDownloadUpdates": false` in `~/.magnitude/config.json`.
- A systemd user unit is documented in `docs/installation/cli-only.mdx:98-130`.
- The `.rpm` is the full desktop app with a polkit helper; skip it.

**Loading the existing GGUF.** [confirmed]

- With `magnitude serve` running: `magnitude models folders add <folder>`, then `magnitude models list`. The file is used in place, with no Hugging Face download.
- UD-IQ4_XS is not in the catalogue (it lists Q2, Q3, Q4 and Q6 XL), so it is a custom model. The format is supported.
- Nobody has reported this file on Intel Vulkan. [unverified]

**Server and tool calls.**

- OpenAI Chat Completions, Responses and Anthropic Messages, with streaming, at `http://127.0.0.1:10100/inference/v1`. An SSH tunnel counts as local.
- Qwen3.6 tool calls use a patched copy of llama.cpp's Qwen3-Coder parser with grammar-constrained output. [confirmed in source, not demonstrated]
- Bug #743: a tool named `call`, or two names differing only by punctuation, fails with HTTP 400 or 500. The fix is unreleased as of 0.3.50.
- Deep-session prefix-cache loss (#704) has a fix listed in 0.3.50, unconfirmed.

**Concurrency.** [confirmed] 16 requests are admitted and the rest refused with a retryable error. There is no slot setting. `modelIdleTimeoutMinutes: null` keeps the model loaded for the bots.

**Licence.** [confirmed] Apache-2.0 across the repository. Not checked: whether the prebuilt binaries match the source, and the drafter weights' licence.

**Telemetry.** [confirmed] No account or analytics library. An update check runs about hourly, even when pinned. It sends an installation key, OS and distro, and CPU, GPU and memory details to magnitude.dev. No off switch was found; a request for one (#812) is open.

## 6. Project health

- A two-founder company; nearly all engine commits are theirs. Y Combinator backing was seen only through a search summary.
- 51 releases in 28 days, with close to half the changelog entries being fixes. The in-house engine is under three months old in public use.
- Intel reports are answered quickly, but several were closed without the reporter confirming.
- [confirmed] No public CI runs on an Intel GPU, and the job that builds every GPU kernel is switched off.
- About 24,600 stars. No price or revenue plan was found.
- inferzero is more fragile as a project (one author, about 200 stars, several releases a day). llama.cpp is the cheapest to keep.

## 7. A fair one-evening test

**Order:** rebuild llama.cpp first (baseline and fallback), then inferzero, then Magnitude last, time-boxed to about an hour.

**Preconditions.**

1. Use Nobara, headless over SSH, with the desktop session, bots and other model servers stopped.
2. Record the Mesa version with `vulkaninfo --summary`.
3. Install pinned. Run `magnitude hardware` and `magnitude devices list` to confirm the Arc GPU is the active device.

**Settings that give it a real chance.**

1. `magnitude memory show`, then `magnitude memory reset` if any limit is set.
2. `magnitude models folders add <folder>`, then `magnitude models context <id> 32k` and `magnitude models drafter <id> none`.
3. `magnitude models show <id>`, then `magnitude models load <id>`. Watch `free` and `journalctl -k -f`.
4. In `~/.magnitude/logs/inference.log`, find "the load's experts are placed". `form=Some(Bank)` or `form=Some(Resident)` is a fair run. `form=None` means streamed: free memory or pin `24k`, then reload.
5. Discard the first load's timings. First-load length is unknown on this chip.
6. Set temperature and top_p explicitly in the client. Magnitude's defaults are 1.0 and 0.95.
7. Compare plain with plain first. Then set `built-in` on the MTP file against llama.cpp with MTP. Try `auto` (the DFlash download) last; its memory cost is unknown.

**Prompt sizes and pass marks** (same as the inferzero plan): a short prompt, 8K and 32K.

- Plain decode after 8K: at least 25 tok/s and at least 1.25x the rebuilt llama.cpp.
- After 32K: at least 20 tok/s.
- First token on a cold 32K prompt within 45 s. That needs about 730 tok/s of prompt reading (est.).
- 50 well-formed tool-call turns through the owner's agent.
- Memory at or under 21 GiB.
- No GPU reset.

A 32K prompt needs a window above 32K. `48k` is an accepted size; if that turns the load streamed, use a ~30K prompt at `32k` and note it.

**Stop rule for Magnitude.** Measure prompt reading first. Stop on any of:

- device lost, GPU hang or an out-of-memory kill;
- `form=None` after one reload;
- an 8K prompt read below about 200 tok/s (est. threshold; the 45 s mark is then out of reach);
- resident short-prompt decode under 20 tok/s, since depth only lowers it.

## 8. What would change the answer, and what could not be verified

**Would change it:**

- a fully loaded 140V result near 20 tok/s or better, on any OS;
- an Intel retest on #356 showing the gap to Ollama closed;
- Magnitude's own output showing the matrix path passing its probe on Xe2;
- PR #637 (INT8 prefill for non-matrix GPUs) merged with Intel numbers;
- a confirmed Lunar Lake Linux load;
- inferzero failing on Nobara. In that case Magnitude only has to beat llama.cpp.

**Could not be verified:**

- any Magnitude speed on Lunar Lake under Linux, or with the model fully loaded on a 140V;
- the memory this file actually needs, the drafter's size, and Nobara's Mesa version;
- whether the 140V passes the matrix probe under any driver;
- the llama.cpp source claims (one researcher's reading only);
- that a pinned 0.3.50 behaves exactly as HEAD reads;
- magnitude.dev's benchmark page (unreachable) and verbatim issue comments (summaries only);
- generation speed at 32K depth on a 140V for any of the three engines.

A developer binary, `magnitude-engine`, exposes a longer tuning budget and a dense KV cache (`inference/engine/cli/src/main.rs:61-66`). It needs a source build, which works against the low-upkeep goal.