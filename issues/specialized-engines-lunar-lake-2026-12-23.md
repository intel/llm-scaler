# Specialized inference engines for the Claw 8 (Lunar Lake): what exists and what to test (2026-12-23)

Nothing was run for this report; every speed is a user or maker report read from GitHub. Number labels: **LNL/Linux** and **LNL/Win** = measured by a user on a Lunar Lake machine (Arc 140V, or 130V where stated); **elsewhere** = other hardware; **maker** = the project's own claim; **est.** = my estimate. Speeds are tok/s.

## 1. Short answer

- **"Strata" is Niko1221/Strata** (MIT, about 68k stars, v0.2.40, committed today) [confirmed]. It has a real code path for the Arc 140V, but its setup script refuses built-in graphics, its Intel engine does not run Qwen3.6-35B-A3B, and every 140V result comes from one Windows user on a source build. It is not tonight's test [corrected: first-pass research ranked it first].
- **"Mental" could not be identified** [unverified]. No engine of that or a similar name turned up. The candidates are Magnitude (a guess, low confidence), a slip for Apple's "Metal", or Project Maya. Magnitude does start on this chip, but the only 140V speeds found are 2-7 tok/s.
- **Does a specialized engine beat llama.cpp and vLLM here today?** On the same chip under Windows, reportedly yes: inferzero runs your exact model and quant at about 31 plain and 43-46 with MTP (LNL/Win, one user), against your vLLM 19 and 27.7. Under Linux on this chip the credible results are for Qwen4 only, from two single users; the one Qwen3.6 figure comes from a 2-star, AI-generated engine. Nobody has tested Nobara or a Claw. So: probably, but unproven.
- **Your llama.cpp anchor of 13.3 is stale** [confirmed]. Current llama.cpp Vulkan ran your exact file at 21.6 on a weaker Arc 130V (LNL/Linux). A rebuild may reach your 20 tok/s target by itself.
- **Worth the evening:** (1) rebuild llama.cpp and re-measure; (2) inferzero, pinned to one release. The fallback is the OpenVINO Model Server test you already planned.

## 2. "Strata" and "Mental"

**Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata)). A C++ engine with hand-written kernels per model family, a hot-expert cache for MoE models, compressed KV cache, and MTP / DFlash2 drafting. Back ends are CUDA, HIP, SYCL and Metal; there is no Vulkan path [confirmed in source]. One person wrote nearly all of its commits, and it releases almost daily. [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) is a separate Rust project with a similar name [confirmed].

On Intel integrated graphics:

- The Lunar Lake path is real code: shared-memory sizing, a 140V-specific kernel rule, an `lnl` build target and a native runner script that names the 140V [confirmed]. But `setup.sh --backend sycl` stops at built-in graphics and the launcher ignores integrated device ids, so you need a oneAPI source build and a hand-written config [confirmed].
- `docs/QWEN36.md` says "The Intel Arc and Mac engines do not run it" [confirmed]. On Intel the candidate is Qwen4-35B-A3B, which needs an extra 10.7-11.5 GB n-gram table file.
- Speeds, all LNL/Win, one user (persano), source build plus his own PR #8639: Qwen4 UD-IQ3_XXS at 32K gave 29.9-34.5 with MTP and 35.0-40.3 with DFlash2 [corrected from "up to 44"; the higher figures are in his fork's notes and were not checked]. UD-IQ4_XS gave 20.3 plain. On the same laptop llama.cpp Vulkan with MTP gave 29.0 decode and 327 prefill on UD-Q3_K_XL. That is 1.0-1.4x over llama.cpp across different quants, and the tester's own note says "Vulkan stays the laptop's daily driver".
- Fixes: the MTP-acceptance fix is in main; the garbage-output fix (#8639) could not be found there [corrected from "fixed upstream"]. On Linux the runner keeps 6 GiB of headroom and may refuse to start at 32 GB [unverified].
- No comparison with vLLM on Intel exists. The 3x decode and 7.8x prefill figures are from a 61 GB Panther Lake machine (elsewhere).

**Mental.** GitHub searches for mental, mentl, mentat, mantle, menta and mentis returned only mental-health apps and unrelated tools. Candidates:

| Candidate | Why it might be meant | On this machine |
|---|---|---|
| [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0, 24.6k stars) | Popular, listed beside Strata by third-party tools, pitched as "kernels tuned to your chip". No page calls it "Mental" [unverified, low confidence] | Vulkan 1.3, ships an .rpm, lists Qwen3.6-35B-A3B [confirmed]. Only 140V figures: about 7 tok/s with experts streamed, 1.84 on another report, plus a crash on ~300-token prompts through 0.3.38 (LNL/Win). Whether the fix holds is [unverified]. "2x llama.cpp" is a maker claim. |
| "Metal" | One letter away. Apple's GPU interface, used by Strata's Mac build and many engines | Cannot use this GPU. |
| [Project Maya](https://github.com/mw00/project-maya) (4.4k stars) | Often named with Strata | Intel results only on discrete cards. |

Tell me where you saw the name, or whether "Magnitude" rings a bell, and I can close this.

## 3. Engines for Intel hardware

| Engine | What it is | Intel back end | 20-35B MoE | Server, tool calls | Numbers on this class | Upkeep | Verdict |
|---|---|---|---|---|---|---|---|
| llama.cpp (baseline) | Your current runtime | Vulkan; SYCL and OpenVINO back ends exist | Qwen3.6, Qwen4, Gemma 4 | llama-server, tools, MTP | Qwen3.6 UD-IQ4_XS 21.6 on Arc 130V (LNL/Linux, Oct). Qwen4 UD-Q3_K_XL + MTP 29.0, prefill 327 (LNL/Win). A July build: 7.4 (LNL/Win) | Lowest | Re-measure first |
| [inferzero](https://github.com/rizagp/inferzero) (Apache-2.0, 197 stars, since Oct) | From-scratch C++ engine for Intel laptop GPUs | Level Zero with XMX; recognises the 140V by device id [confirmed] | Qwen3.6-35B-A3B, Gemma 4 26B-A4B, Qwen4 (experimental); reads UD-IQ4_XS GGUF | OpenAI, Anthropic and Ollama APIs; schema-constrained tool calls; two slots | Qwen3.6 UD-IQ4_XS: 30.8 plain, 43.5-45.6 MTP, 52.9-53.6 DFlash2 on code, short prompts; prefill 1,107 at 4K and 864 at 32K; 17.6-18.4 GiB (LNL/Win, one user, issue comments only). Qwen4: 27.3-28.1 plain, 32.8-33.1 MTP, prefill 196-222 at 4K (LNL/Linux) | Prebuilt tarball; 328 release tags in ten weeks; one developer with no Lunar Lake machine | **Test first** [confirmed] |
| [OpenVINO Model Server](https://github.com/openvinotoolkit/model_server) (Apache-2.0, 2026.5.1) | Intel's server on OpenVINO GenAI | OpenVINO GPU | Official INT4 Qwen3.6-35B-A3B (about 18.3 GiB); Qwen4 not in a stable release | OpenAI API, tool parsers, prefix cache, MTP, DFlash-2 | Qwen3-Coder-30B 38.6 median on short prompts, 12.7 end to end on a 5.3K prompt. Qwen3.6 35.0 decode, 525 prefill at 441 tokens, via GenAI (all LNL/Win). About 39 / 34 / 27 at 3.4K / 11.5K / 24K (est., from another project's ratios). No Linux number | Docker, Intel-staffed. Overlapping requests at long context wipe the main conversation (#4820, unfixed); can stay broken after a GPU memory error (#4469) | Fallback [corrected from "test first"] |
| [ArcAngel](https://github.com/itstxl/arcangel) (MIT, 79 stars, v1.3.0) | SYCL engine for Xe2 with per-model kernels | SYCL, `lnl_m` target | Qwen4 only by manual install; Inkling 2 Mini supported; no Qwen3.6, Gemma 4 or IQ4_XS | OpenAI API, tools, one request at a time | Qwen4 UD-Q2_K_XL + MTP: 41.6 fresh, 37.9 at 32K, 35.2 at 96K, prefill about 400, 22-24 GiB in use (LNL/Linux, one user). Inkling Q4: 21 against about 12 for llama.cpp (LNL, OS not stated) | oneAPI build or Docker; a month old | Wait [corrected from "test first"] |
| Strata | Section 2 | SYCL | Qwen4 only | OpenAI and Anthropic APIs, tools | Section 2 | Highest | Watch |
| Magnitude | Section 2 | Vulkan | Qwen3.6, Qwen4 | OpenAI API | 2-7 (LNL/Win) | .rpm | Not now |
| llama.cpp OpenVINO back end | OpenVINO inside llama-server | Validated on a 258V under Ubuntu | MoE on GPU in f16 only; IQ4 files unconfirmed | llama-server | None for this model class | Low | Side check |
| RustingStrata | Rust GGUF engine | Experimental Vulkan with integrated-GPU handling, no XMX [corrected: "no Arc support" was wrong] | Qwen3.6, Qwen4, Gemma 4 | OpenAI API; tool calls unverified | None; Arc A770 about 31 decode (maker, elsewhere) | One binary; licence is not open source | Skip |
| [sycl-infer](https://github.com/notsyncing/sycl-infer) (2 stars) | SYCL engine, "entirely AI-generated" per its README | SYCL | Qwen3.6 UD-Q4_K_M | OpenAI API, tools | About 30 / 23 / 19 at 3.4K / 11.5K / 24K (LNL/Linux, author) | One author | Skip; decodes at 0.68-0.76x of OVMS by its own table |
| NoLlama, OpenArc, RustedVINO | Servers over the same OpenVINO runtime | OpenVINO | As OVMS | OpenAI API, tools | NoLlama, Coder-30B inside an OpenCode session: 15.7 against 17.2 for Ollama Vulkan; cold prefill 260 against 83 (LNL/Win) | Small teams | Watch |
| nemotron-npu, xe-serve, XeStrata | NPU-only engine; Level Zero engine; Fedora-packaged Strata fork | NPU / Level Zero / SYCL | One 30B model / Qwen4 / Qwen4, Qwen3.6 | OpenAI API | nemotron-npu 32.5-34.7, prefill 142-198 (LNL/Linux, author). Others: none | Small | Watch [unverified] |

## 4. Other specialized engines, and what transfers

| Engine | Built for | Why it does not apply |
|---|---|---|
| Talus, FastFlowLM | AMD Strix Halo, Ryzen AI | No Intel path |
| PolyStrata, Speedy | NVIDIA (Speedy also Mac) | No integrated Intel support |
| intel-arc-inference-server, B-Line | Discrete Arc Pro cards | No Lunar Lake build; 43 GB model packs |
| TinyStrata, CodeXTF2 packages | Panther Lake B390 | Windows only |
| Metal and MLX engines, Nexa/GenieX | Apple, Qualcomm | Wrong hardware |
| vllm.xpu, Intel llm-scaler | vLLM on Intel | The upkeep you paused; vllm.xpu's 27.69 equals your 27.7 and is not independent evidence |
| ipex-llm | Archived | Unmaintained, known security issues |
| MLC-LLM, ONNX Runtime GenAI, LiteRT-LM, infr | Portable runtimes | No gain shown on Xe2 |
| Plinth, Lemonade | Launchers | Add no speed |

Ideas that transfer to a shared-memory Xe2 chip: kernels tuned per weight format (integer dot product for decode, XMX for prompts); MTP or DFlash2 drafting, which accounts for most of the gap between the low 20s and 33-45; one memory pool with no second copy of the experts; reading Qwen4's n-gram table from SSD; larger prompt chunks (+54% prefill on a 140V, LNL/Linux). Ideas that do not: splitting experts between CPU and GPU, VRAM-sized expert caches, multi-GPU splitting.

## 5. Ranking by expected gain per hour

Baseline: rebuilding llama.cpp, about one hour, expected 13.3 to about 21 plain and the high 20s with MTP (est.), with no new upkeep.

1. **Rebuild llama.cpp and re-measure.** Every other engine is judged against this number. Also compare UD-IQ4_XS with a K-quant: on an older Intel GPU the IQ file ran at 11 against 17 (elsewhere).
2. **inferzero, 1-1.5 hours.** If the Windows figures carry over: about 1.4x plain and 2x drafted over a current llama.cpp, and 3x the prefill (est.).
3. **OpenVINO Model Server in Docker, 1-2 hours plus an 18 GiB download.** Expect 27-39 decode depending on prompt length and 400-550 prefill (est.), below your old vLLM prefill.
4. **ArcAngel: wait** for an official Lunar Lake Qwen4 recipe. Today it means a 2-bit Qwen4 and nearly all of the machine's memory.
5. **Strata: watch.** Half a day of build work for 1.0-1.4x, on a different model.
6. **Magnitude, sycl-infer, RustingStrata: skip.**

## 6. One-evening test plan

**Model:** your existing `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, plus the MTP build (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`) for drafted runs. DFlash2 needs a separate drafter file; skip it tonight. Use one script against both engines:

```bash
# first-token time on a cold long prompt (run right after server start)
curl -s -o /dev/null -w '%{time_total}\n' http://127.0.0.1:$PORT/v1/chat/completions \
  -H 'Content-Type: application/json' -d @prompt32k_max1.json   # "max_tokens": 1
# decode: same prompt file with "max_tokens": 400; tok/s = completion_tokens / (total - first-token time)
```

Prepare prompt files of about 500, 8K and 32K tokens from a real coding session.

**Step 1, baseline (60 min).**

```bash
cd llama.cpp && git pull
cmake -B build -DGGML_VULKAN=ON && cmake --build build --config Release -j
./build/bin/llama-server -m Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -ngl 99 -c 32768 --jinja --host 127.0.0.1 --port 8080
```

Record plain decode and first-token time at the three sizes, then repeat with the MTP file and the MTP option your build's `--help` lists. Call the plain 8K decode **B**.

**Step 2, inferzero (90 min).**

```bash
ldd --version | head -1        # needs glibc 2.39 or newer
sudo dnf install intel-compute-runtime oneapi-level-zero   # package names from memory; confirm with dnf search
mkdir ~/inferzero && tar -xzf inferzero-<version>-linux-x64.tar.gz -C ~/inferzero
```

Take one release tarball from the releases page and keep that version. Start its server on 127.0.0.1 with the same GGUF, following `docs/install.md`; the research did not capture its flag names, so I quote none. Leave Qwen4 for another day.

**Pass marks**

| Measure | Your anchor | Pass |
|---|---|---|
| Plain decode after an 8K prompt | llama.cpp B; vLLM 19 | at least 25 and at least 1.25 x B |
| Decode after a 32K prompt | 20 wanted | at least 20 |
| MTP decode at 8K | vLLM 27.7 | above 27.7 and above llama.cpp with MTP |
| First token, cold 32K prompt | vLLM 750-1000 prefill, so 32-43 s (est.) | 45 s or less, and faster than llama.cpp |
| 50 tool-call turns with your coding agent | Works on llama.cpp | 50 of 50 well-formed calls, no restart, `free -h` at or under 21 GiB used, no GPU "device lost" in `dmesg` |

**Stop rule.** Stop if inferzero has not produced a correct answer after 45 minutes, if neither plain nor MTP decode at 8K beats the llama.cpp equivalent by 15%, or at three hours total. Do not chase a newer release.

**Fallback, OpenVINO Model Server.** The device line and the cache setting come from its long-context guide; check the other flag names against the 2026.5.1 docs, and pin that version's tag.

```bash
docker run -d --rm --device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) \
  -p 8000:8000 -v ~/ov-models:/models:rw openvino/model_server:latest-gpu \
  --source_model OpenVINO/Qwen3.6-35B-A3B-int4-ov --model_repository_path /models \
  --task text_generation --target_device GPU --rest_port 8000 --cache_interval_multiplier=64
```

Before the tool-call test, add `--tool_parser` with the parser the model card names. Use only the official `OpenVINO/` build: a community conversion ran at 1.59 (LNL/Win). Send one request at a time, and apply the same pass marks.

## 7. How this fits the earlier decision

The decision stands: llama.cpp for daily use, vLLM paused. Step 1 strengthens it, because the baseline is probably 60% faster than the number the decision rested on (est.). A specialized engine comes in only as a pinned binary beside llama.cpp, after it passes; following inferzero's release stream would recreate the vLLM upkeep problem. If it becomes the shared endpoint for the coding agent and both bots, keep it on localhost and test overlapping requests first; put a one-at-a-time queue in front of OpenVINO Model Server. Moving to Qwen4 is a separate decision: every fast Qwen4 setup found sits at or above your 21 GiB ceiling.

## 8. What could not be verified

- Any engine on Nobara, on a Claw 8, or at a handheld power limit; the 140V figures come from laptops.
- Any Linux number on Lunar Lake for Qwen3.6-35B-A3B from inferzero, OpenVINO or Strata.
- Decode after a long prompt on a 140V for inferzero, Strata, OpenVINO GenAI or llama.cpp. The 31-54 headline figures are 256-token answers to short prompts.
- inferzero's Qwen3.6 figures: they exist only in one user's issue comments, read through a summarising fetch, with one inconsistency (27.49 against 29.48). A later set (prefill 1,233-1,251 at 4K) was not re-checked.
- Independence: every Lunar Lake number comes from a handful of individual users; none is a maintainer or CI run.
- Strata: the star count passed one of two checks; the garbage-output fix and start-up at 32 GB on Linux are open.
- Magnitude: whether the crash fix holds, and its speed with the whole model in memory.
- The "Mental" identification.
- XMX: the vllm.xpu README says the 140V has none; an inferzero log shows it working on a 258V. This matters only if vLLM work resumes.
- An official OpenVINO build of Qwen4, the right OVMS tool parser for Qwen3.6, and whether llama.cpp's OpenVINO back end accepts IQ4_XS files.
- XeStrata, xe-serve, nemotron-npu, RustedVINO, OpenArc and NoLlama were not re-checked; ik_llama.cpp was not examined.
