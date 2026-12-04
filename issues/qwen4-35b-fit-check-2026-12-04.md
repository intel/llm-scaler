# Qwen 4 35B on the Claw 8: what was released and will it work (2026-12-04)

Tags: [confirmed] = checked first-hand in code or a page today; [corrected] = an earlier research claim changed by the skeptic pass; [unverified] = search snippet or estimate only. "est." = not measured on this console.

## 1. Short answer

- **What it is:** "Qwen 4 35B" is the official `Qwen/Qwen4-35B-A3B` (plus an FP8 sibling), released 2026-12-04. It is the only open-weight Qwen4 model. [confirmed]
- **llama.cpp (Vulkan):** probably yes, with a new build (b12969 or later). This is inferred from code: nobody has reported running it on any Intel GPU. [unverified on hardware]
- **vLLM with Intel XPU:** no. Every tag and `main` refuse the architecture on XPU, and stock vLLM does not load this checkpoint on any hardware yet. [confirmed]
- **Quantization:** Unsloth UD-IQ3_XXS fits at 32K context (about 17.9 GiB, est.). UD-IQ4_XS lands at 20.4-21.5 GiB (est.), at or over your ~21 GiB ceiling; it fits only at about 16K context. [corrected]
- **Speed:** est. 9-14 tok/s, about 11 central, and 8-12 with a full 32K context. That is below your 20 tok/s target and about half of what Qwen3.6 does on your vLLM stack (19, or 27.7 with MTP, measured). [corrected]
- **Decision:** stay on Qwen3.6-35B-A3B for daily use. No benchmark, maker or independent, compares Qwen4 with Qwen3.6, and early reports show language mixing and unproven tool calling.
- **If you want to try it now:** use a DGX Spark with the `vllm/vllm-openai:qwen4` image and the FP8 checkpoint. Another Spark user measured 42-48 tok/s on release day.

## 2. What Qwen 4 35B is

**Names and date.** `Qwen/Qwen4-35B-A3B` (BF16) and `Qwen/Qwen4-35B-A3B-FP8`. The QwenLM/Qwen4 README dates it 2026-12-04 (evening of 12-03 US Eastern). [confirmed] https://github.com/QwenLM/Qwen4

**Variants.** There is no open dense, coder, VL-only or other-size Qwen4. Qwen4-Max is API-only; a 27B is rumoured only. [confirmed from README; rumour unverified]

**"Qwen4Exp".** This is the architecture name, first shipped in August with the preview Qwen3.8-Flash-Next. The checkpoint itself declares class `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`. llama.cpp maps that onto its `qwen4exp` code; stock vLLM does not yet. [corrected]

**License.** Apache-2.0, per a third-party repo and news snippets. The Hugging Face card could not be opened. [unverified]

**Architecture versus Qwen3.6-35B-A3B** (vLLM blog and recipe, llama.cpp code):

| | Qwen3.6-35B-A3B | Qwen4-35B-A3B |
|---|---|---|
| Main weights / active | 35B / 3B | 35B / 3B nominal; about 3.35B computed (est.) |
| Layers | 40: 10 x (3 Gated DeltaNet + 1 attention) | same layout |
| Experts | 256 routed, top-8, + 1 shared | same |
| Attention | gated full attention | Qwen Sparse Attention: an indexer picks the top 2,048 tokens |
| Extras | none | 4-stream gated residual; 20B n-gram embedding table; 2B MTP module |
| Context | n/a | 1M native |
| Input | n/a | text, image, video |

The n-gram table is the big practical change: 20.5 GB in FP8, 41 GB in BF16, on top of the main weights.

**Behaviour changes.**
- It thinks by default at "high" effort; `reasoning_effort` takes xhigh, high, low or off.
- Tool calls keep the Qwen3-Coder XML format.
- Tool results now use a new `tool` role, and the tokenizer has a new `qwen4` pre-tokenizer. Qwen3.6 templates and older llama.cpp builds will not work. [confirmed, llama.cpp commit 74e7f44]

**Benchmarks, maker-reported** (the official chart is an image; all figures come from secondary snippets) [unverified]:

| Benchmark | Qwen4-35B-A3B |
|---|---|
| DeepSWE v1.1 | 61.8 |
| NL2Repo | 51.7 |
| GPQA | 86.9 |
| Terminal-Bench 4.1 | 21.2 |

The maker compares against Qwen3.8-27B, Qwen3.8-Flash-Next and Inkling 2 Mini, not Qwen3.6. Qwen3.6's headline was SWE-bench Verified; Qwen4 reports DeepSWE instead, so the two share no benchmark. [confirmed]

**Independent results.**
- Artificial Analysis index 25 on v5.0.2 (snippet). Qwen3.6 is listed at 32 (reasoning) and 24-25 (non-reasoning) on an unclear index version, so this does not show Qwen4 ahead. [unverified]
- One tester found Chinese characters in 5% of German answers with thinking off (31 of 609) and 11% with thinking on (65 of 609). Qwen3.6 scored 0 of 336. It appears on official FP8 too, so quantization is not the cause. [confirmed, https://github.com/QwenLM/Qwen4/issues/15]
- No SWE-bench Verified, Aider or independent tool-calling evaluation exists yet.

## 3. llama.cpp

**Minimum build.** PR #33626 merged 2026-12-03; the first tag is b12969. Use b12973 or newer (b12987 is current). Your March build cannot load the files. [confirmed]

**Vulkan.** Every new operation has a Vulkan shader, and nothing excludes Intel or Lunar Lake. If a shape check fails, llama.cpp runs that operation on the CPU instead of refusing to load, so failure shows as low speed. Check the load log for CPU-assigned operations. [confirmed in code; untested on Intel]

**The n-gram table.** It is read lazily from disk by default (`--lazy-mode auto`, needs mmap), so it does not count toward resident memory. [confirmed] Do not use `--no-mmap` or `--lazy-mode off`. Set `-c` by hand: the automatic memory fit ignores the table on unified-memory machines (#33662).

**GGUF files** (table included in totals):

| File | Total | Backbone only | Source |
|---|---|---|---|
| Unsloth UD-IQ3_XXS | 28.7 GB | 17.2 GB | snippet |
| Unsloth UD-IQ4_XS | 32.0 GB | 20.5 GB | snippet |
| Unsloth UD-Q4_K_XL | 36.2 GB | 23.02 GiB | load log in #33673 [confirmed] |
| ggml-org Q4_K_M | 36.0 GB | about 21.9 GB | snippet |

**Flags.**

```
llama-server -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --jinja -c 32768 -ngl 99
```

The second shard is found automatically. Optional MTP: `--spec-type draft-mtp --spec-draft-n-max 1`.

**Known issues.**
- MTP draft depth 2 or more crashes on CUDA (#33673, open). Depth 1 gave +16-20% there. Nothing is known for Vulkan.
- The tool-call leak #30118 is not fixed, and Qwen4 goes through the same parser. Whether Qwen4 triggers it is unknown.
- The Intel Vulkan corruption race #32370 is not fixed. Keep `GGML_VK_DISABLE_ASYNC=1` as the workaround.
- Quant recipes are still moving (PR #33685 open), so today's download may need repeating.

**Tool calling.** Not established. There is one single-call smoke test on vLLM. One measurement on a 4-bit file shows the model leaning away from emitting `<tool_call>` where the full-precision model emits it (one prompt, gufo notes). [unverified]

## 4. vLLM on Intel XPU

**Today: no.**

- Stock vLLM has no `qwen4_moe` class and no `qwen4` tool or reasoning parsers. PR #71659 adds them and is open with two approvals. Only the `vllm/vllm-openai:qwen4` Docker image (NVIDIA, AMD) serves this model. [corrected]
- On XPU, every tag from v0.29.0 to v0.35.0rc1, and `main`, raise `NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")`. [confirmed]
- The real Intel port is PR #71866, opened today and stacked on #71659. It was tested on four Arc Pro B70 cards with BF16 and FP8 only, has merge conflicts and no review. The older #61607 chain targets Qwen3.8-Flash-Next and is no longer the relevant one. [corrected]

**What it would need on your machine.**
- torch 2.15.0, triton 3.9.0+xpu and vllm-xpu-kernels 0.1.18 (not on PyPI; changes the XPU MoE API). Your v0.33 stack has torch 2.14 and kernels 0.1.15.4.
- Kernels `main` gained Qwen4 SYCL kernels on 2026-12-02 (#716), in no tag yet. [corrected]
- Lunar Lake is not in the prebuilt device list, so a local rebuild is needed, as you do now. This is a build default, not a gate.
- A checkpoint format that fits. The official FP8 backbone alone is 39.7 GB. The PR's expert formats are BF16, block-FP8, MXFP8 and MXFP4; your symmetric INT4 GPTQ path is not listed. [unverified]
- MTP exists in the PR but is undemonstrated on Lunar Lake.

**Resume trigger: no.** I did not have the reviews' exact trigger list, so I judge on substance. This release gives vLLM-XPU nothing you can run, and Qwen3.6 still works on the frozen stack. A trigger would be #71659 and #71866 in a tagged release, plus a 4-bit checkpoint shown on XPU at about 20 GiB or less.

## 5. Fit and speed on this console

| Model and quant | Runtime | Disk | Resident at 32K | Decode | Fits ~21 GiB |
|---|---|---|---|---|---|
| Qwen3.6 UD-IQ4_XS | llama.cpp Vulkan | 17.7 GB | 17.7-18.7 GiB (est.) | 13-20 tok/s (est.); 13.3 measured on predecessor, March build | yes |
| Qwen3.6 GPTQ INT4 | vLLM-XPU v0.33 | n/a | 18-20 GiB (measured) | 19 tok/s; 27.7 with MTP (measured) | yes |
| Qwen4 UD-IQ3_XXS | llama.cpp Vulkan | 28.7 GB | about 17.9 GiB (est.) | 9-14 tok/s (est.) | yes, 3-bit |
| Qwen4 UD-IQ4_XS | llama.cpp Vulkan | 32.0 GB | 20.4-21.5 GiB (est.) | 9-14 tok/s (est.); 8-12 at full context | at or over |
| Qwen4 UD-IQ4_XS, 16K context | llama.cpp Vulkan | 32.0 GB | about 20.5 GiB (est.) | 9-14 tok/s (est.) | barely |
| Qwen4 UD-Q4_K_XL | llama.cpp Vulkan | 36.2 GB | over | n/a | no |
| Qwen4, any | vLLM-XPU | n/a | n/a | not runnable | n/a |

Notes:
- The earlier "18-19.6 GiB with 1.5-3 GiB spare" for IQ4_XS was about 2 GiB too low. [corrected]
- The speed range comes from 13.3 tok/s times 0.68-0.85, cross-checked against a Strix Halo measurement (42.5 tok/s at depth 0, 35.4 at 32K). No Intel measurement exists. [unverified]
- MTP at depth 1 might add 15-20% (est.), giving about 13 tok/s central.
- Prefill at depth will suffer more than decode: Strix Halo lost 41% prefill speed at 32K.

## 6. Recommendation

| Job | Now | Why |
|---|---|---|
| Coding agent | Stay on Qwen3.6 | Tool calling unproven; est. half the speed; thinking defaults to high |
| Telegram bots | Stay on Qwen3.6 | Language mixing if they answer in anything but English; slower |
| General assistant | Stay; try Qwen4 on a Spark | Best place to judge quality on your own tasks at 42-48 tok/s |

What would change the answer:
- An Intel Vulkan measurement at or above about 15 tok/s.
- An independent same-benchmark win over Qwen3.6, or a clear win on your own task set.
- 50 clean tool-call turns on a 4-bit or 3-bit GGUF.
- A fix or explanation for the language mixing.
- For vLLM: the two PRs merged and a 4-bit XPU checkpoint.

One free gain regardless: rebuild llama.cpp and re-measure Qwen3.6. The Intel Vulkan work merged since March helps it too.

## 7. One-evening A/B test on the device

Setup: build llama.cpp b12973 or newer. Download UD-IQ3_XXS (fits at 32K); use UD-IQ4_XS at 16K if you prefer 4-bit. Run every step on Qwen3.6 UD-IQ4_XS with the same build first. The pass marks below are my suggestions.

| Step | What to do | Pass mark |
|---|---|---|
| 0. Load | Start at 32K; read the log; watch memory | No operations on CPU; resident at or under 21 GiB; no swap |
| 1. Corruption | Same 24K-token prompt five times at temperature 0; repeat with `GGML_VK_DISABLE_ASYNC=1` | No garbage; answers consistent across runs |
| 2. Speed | Decode and prefill at near-empty context and at about 28K depth; then MTP depth 1 | At least 80% of Qwen3.6 on the same build, and at least 12 tok/s shallow |
| 3. Tool calls | 50 turns through your real agent, effort low and off | 50 of 50 structured calls; zero tool text in message content; zero bad arguments |
| 4. Personal tasks | 10 tasks: 5 coding, 3 bot prompts, 2 general; score blind | Qwen4 better on at least 2 more tasks than Qwen3.6 |
| 5. Language | 20 bot replies in each non-English language you use | Zero stray-script words |

Switch a job only if steps 0, 1 and 3 pass and either step 2 or step 4 passes for that job.

## 8. What could not be verified

- The Hugging Face model card, config and license text (huggingface.co blocked).
- Every GGUF size except UD-Q4_K_XL; all others are search snippets.
- Any run on Intel Arc, Lunar Lake or Intel Vulkan; all speeds for this console are estimates.
- Whether MTP works on Vulkan, and whether #32370 applies under the `xe` driver.
- Maker benchmark figures (chart is an image) and Artifact Analysis scores (snippets only).
- Quality of the IQ3_XXS and IQ4_XS quants; only UD-Q4_K_XL has one partial measurement.
- Tool-calling reliability over many turns, on any runtime.
- Whether PR #71866 supports INT4 GPTQ experts, and when it or #71659 will merge.
- The Spark figures (42-48 tok/s): read from one user's repository, not reproduced.
- The reviews' written list of resume triggers was not in my inputs.

To check the first two first-hand, allow huggingface.co and unsloth.ai in the session's network settings.
## Addendum: vLLM support re-checked at source (2026-12-04, 15:55 UTC)

Checked directly: vLLM tags and `main` registry, the Qwen4Exp model code on `main`, PR refs, Docker Hub,
vllm-xpu-kernels tags and PyPI, and the pages of PRs #71659 and #71866 (the first page was partly
truncated, so its review details are from a summary and marked).

- **Stock vLLM still cannot load `Qwen/Qwen4-35B-A3B`.** The registry on `main`, v0.35.0rc1 and v0.34.0
  lists only `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` and `Qwen4ExpMTP`. The checkpoint's
  class `Qwen4MoeForConditionalGeneration` is added by PR #71659 "[Model] Add Qwen4 MoE" (opened Dec 3,
  open; two approvals reported [summary]; CI still running). It adds the class, native chat rendering,
  `qwen4` reasoning and tool parsers, and an NVFP4 KV cache for the sparse-attention layers. Its tuning is
  for NVIDIA and AMD only; no release target is shown.
- **Intel XPU still refuses the architecture.** `vllm/models/qwen4_exp/__init__.py` on `main` raises
  `NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")` when the platform is XPU.
- **The Intel port is PR #71866 "[Qwen4][XPU] Enable Qwen4 MoE"**, opened Dec 4 by an author who signs
  commits with an intel.com address, stacked on #71659. Open, no reviews, labelled needs-rebase (no merge
  ref exists). Body: "an XPU implementation adapted from the NVIDIA backend, reusing existing XPU kernels".
  Validated on 4 × Arc Pro B70 with tensor-parallel 4 and MTP 3, BF16 and FP8 checkpoints, a GSM8K run and
  five multimodal smoke tests. No speeds given. No INT4, GPTQ, AutoRound or MXFP4 test, no single-card
  result, and no mention of integrated GPUs or Lunar Lake.
- **Images.** `vllm/vllm-openai:qwen4` exists (x86_64 and arm64, CUDA 13.2, pushed Dec 4 02:03 UTC). The
  XPU image has nightlies only and no Qwen 4 tag.
- **Kernels.** Tags v0.1.17 and v0.1.18 exist; PyPI is still 0.1.16.4.

**Correction to section 1 and section 6 (DGX Spark).** The advice to try Qwen 4 on a Spark with the
`qwen4` image needs a caveat. In the #71659 thread a user reports that image failing on DGX Spark
(issue #71760): the NVFP4 sparse-attention KV path rejects the Spark's GPU generation, and the PR author
says that integration is planned but not in the image. The same user reports `--kv-cache-dtype fp8`
works on the Spark, and a community workaround exists (eugr/spark-vllm-docker #475). So on a Spark: use
the FP8 KV cache flag or that community build, and expect rough edges this week.

**What this means for the console.** Unchanged, and now with a clearer path to watch. Qwen 4 on vLLM-XPU
needs, in order: #71659 merged; #71866 rebased, reviewed and merged; a tagged release containing both; a
kernels release on PyPI that matches; a 4-bit expert checkpoint format the XPU path accepts; and evidence
on a single card. Only the first is close. An Intel engineer porting on release day is a good sign for
Intel's commitment to this model family on Arc, but the target is four 32 GB discrete cards, which is
roughly four times your memory.
