# inferzero in depth, Strata with Qwen 4, and a console test runbook (2026-12-23)

Nothing here was run on the console, and no release binary was downloaded or run. Both projects were read from source: inferzero at b1aef07, Strata at 715c2c3b. Tags: [confirmed] checked in source by a second reader; [corrected] differs from the earlier findings; [unverified] could not be checked. Each number says where it was measured; "est." marks an estimate.

## 1. Short answers

**Does Qwen 4 35B fit under Strata?** On paper yes, in a 3-bit file (UD-IQ3_XXS, about 18 GiB at 32K, est.) or a 2-bit one. Treat the 4-bit file as not fitting. But nobody has built or run Strata on this chip under Linux, its installer refuses this GPU, and it cannot run your current Qwen3.6 on Intel [confirmed]. It is not the first thing to try.

**What is inferzero?** A from-scratch engine written by one person for Intel laptop graphics. It runs your exact daily file. One Windows owner of your chip measured 31-32 tok/s plain, 43-46 with MTP on code, and 32K prompts read at about 960 tok/s, in 17.5-19 GiB. Nobody has published Qwen3.6 on this chip under Linux. It changes several times a day, so pin one version.

**Should it be tested on the console?** Yes, once, carefully. I cannot run it, because the console is not connected to this session; section 6 is the runbook. Build it from source at one tag and run it as a locked-down service, never as yourself. I put the chance that it answers sensibly by the end of the first evening at 70-75 %, and that it meets the whole goal within a weekend at 60-65 % (est.).

## 2. Qwen 4 35B under Strata on this console

"Resident" is an estimate: exact weight size, plus int8 cache, MTP drafter and about 1.2 GiB of buffers. Strata's own floors are 1-2 GiB lower, so the table is cautious. On Linux Strata keeps 6 GiB free and refuses a model that does not fully fit (`engine/sycl/src/core/expert_cache.cpp:212-275`, `generate.cpp:5727-5745`) [confirmed]. All speeds are Lunar Lake Windows, one laptop, prompts of about 4.5K tokens.

| File | Resident at 16K / 32K / 64K, GiB (est.) | MemAvailable needed at 32K (est.) | Verdict | Speed (Lunar Lake Windows) |
|---|---|---|---|---|
| UD-IQ2_XXS (not in Strata's menu) | 12.9 / 13.0 / 14.4 | about 19 | fits | 37-42 tok/s with DFlash2; 15.16 GB of system RAM in use at 64K |
| GSQ-RCO IQ2_S to IQ3_S | 13.9-16.9 / 14.1-17.1 / 15.4-18.4 | 20-23 | fits | none found on this chip |
| UD-IQ3_XXS | 17.8 / 18.0 / 19.3 | 24-25 | fits from a fresh boot only | MTP 30-34; DFlash2 36-43; 20.12 GB of system RAM in use at 32K |
| UD-IQ4_XS | 20.9 / 21.0 / 22.4 | about 27 of 30.9 | treat as no | 20.3 plain; 34.1 with MTP; every run hit the tester's 2 GB free-RAM stop |
| UD-Q4_K_M and larger | 23.7 and up | 30 and up | no | none |

Corrections to the earlier findings:
- The 11.5 GB n-gram table is read from the SSD by default and takes no RAM (`generate.cpp:867-870`) [corrected].
- 64K costs about 1.3 GiB more than 32K, because the memory reserve doubles above 32K (`engine/sycl/setup_intel.py:471-475`) [corrected].
- The 306-320 tok/s prompt speed needed an opt-in switch, `STRATA_PF_XMX=2`; without it the same laptop read 181 tok/s. A cold 32K prompt would take about 100 s with the switch and 180 s without (est.) [corrected].
- The garbage-output fix is now in the main source (`engine/sycl/src/core/verify.cpp:3444-3475`) [corrected]. Nobody has run current main on a 140V.

**Linux build reality.** `setup.sh` refuses built-in graphics (`engine/sycl/setup_intel.py:70-72, 489-492`) [confirmed]. You would need:
- oneAPI DPC++ 2026.1 or newer, oneMKL, cmake and ninja. Fedora steps: not found; see `docs/INTEL_ARC.md:84-114` (apt only).
- A build with `-DSTRATA_GEOMETRY=q4_lite`. The documented line omits it, and the default shape is for another model (`engine/sycl/CMakeLists.txt:24`) [corrected].
- A hand conversion with `terminal/tools/qwen4_split_gguf.py`, `terminal/tools/iq_pack.py --compat-bf16` and `terminal/tools/make_profile.py` (`docs/QWEN4_35B.md:34-76`), then a hand-written config.
- The server start `terminal/.venv/bin/python terminal/serve/server.py --engine strata --config <file>.json --port 8080` (`docs/INTEL.md:179`) [corrected].

A Panther Lake owner on Linux reports random engine stops every 30-80 minutes (issue #9272, elsewhere, open).

**Verdict.** The 3-bit file should fit if you get Strata running: 25-30 % the first evening, 50-55 % within a weekend (est.). It also means changing model and dropping about one bit of precision.

**Qwen 4 on the other engines.**
- llama.cpp: the earlier estimate was 17.9 GiB at 32K and 9-14 tok/s for UD-IQ3_XXS (est.). One run gave 29.0 tok/s with MTP on UD-Q3_K_XL, with 0.05 GB of RAM left (Lunar Lake Windows).
- inferzero: the only Qwen 4 results on this chip under Linux (Fedora 45). UD-IQ4_XS gave 25.4 tok/s plain in 21.37 GiB, just over your ceiling, and 32.8-33.1 with MTP. UD-IQ3_S gave 26.6-28.1 in 20.21 GiB. Its exact mode reads prompts at 277-388 tok/s (Lunar Lake Windows), so a cold 32K prompt takes 85-120 s (est.).

No engine has a measured Qwen 4 figure on this chip that would read a cold 32K prompt in 45 seconds. If you want Qwen 4, try it on inferzero after the Qwen3.6 test passes, before Strata.

## 3. inferzero explained

**What it is.** A C++ engine with its own OpenAI-style server, streaming and tool calls, under Apache-2.0. Intel's driver compiles its GPU code on your machine at first start; the result is cached and run through Level Zero (`zero/clrt.h:3335-3391`). It recognises the 140V by PCI id and gives it its own defaults (`zero/gemm/kind.h:46`) [confirmed].

**Where the speed comes from.**
- Generation: separate hand-written integer code for each GGUF number format. llama.cpp's Vulkan path uses general float code for this format on Intel; that is a reading of its source, not a profile [unverified].
- Prompt reading: chunks of 1,152 tokens or more unpack each group of experts once and multiply on the chip's matrix units (`zero/gemm/strategies/expert.h:168-177`).
- Drafting: a small model guesses several tokens and the main model checks them.

Plain generation is about 1.4-1.6 times your anchors: 30.8-32.1 tok/s (Lunar Lake Windows) against 21.6 for llama.cpp (elsewhere, a 130V on Linux) and 19 for vLLM (this console). These compare different machines.

**Modes.** "Precise" and "fast" apply to Qwen 4 and Flash Next only; Qwen3.6 has one mode (`tools/server.cpp:1733-1746`) [confirmed]. For Qwen 4, fast mode is less exact than the project's own limit, so use precise for tool calls.

**Drafting.** MTP needs the MTP variant of your file and `--mtp`. DFlash2 needs a separate 1.05 GB drafter; it helped code (about 53 tok/s) and hurt prose (34-35, below MTP's 39) (Lunar Lake Windows). A default changed on 22 December can make drafting useless in non-Latin languages (issue #272, elsewhere); check this if a bot answers in one.

**Memory.** Everything shares one pool. Measured: 17.42 GiB at a 1K context, 18.42 with DFlash2 (Lunar Lake Windows). 32K adds about 0.33 GiB, so expect 17.8-18.8 GiB (est.). On Linux the engine holds back at least 4.5 GiB of the RAM free at load (`src/igpu_share.h:15-34`) [confirmed]. If memory is short it shrinks its expert cache and reads from the SSD, which works but is slow. `--ctx auto` plans 128K for this model, so set 32768. The first start writes a second copy of the experts, about 16 GB (`USAGE.md:226-231`).

**Unfinished or risky.**
- The maker has no Lunar Lake machine. December has 114 releases so far.
- Wrong-answer bugs have occurred and been fixed: one on this GPU class in November (small models), one in Qwen 4 drafting on 22 December.
- The time limit that would catch a stuck GPU job is off by default (`docs/gpu-failsafe.md:14`). After a hang on built-in graphics the engine refuses to start until a reboot [confirmed].
- A tool call can be lost inside the model's reasoning (issue #215, open, another model).

## 4. The evidence

| What | Figure | Where measured |
|---|---|---|
| Qwen3.6 UD-IQ4_XS, plain | 30.8-32.1 tok/s | Lunar Lake Windows, one owner |
| Same, MTP | 43.5-45.6 code; 38.9-39.2 prose | Lunar Lake Windows, 256-token answers |
| Same, prompt reading | 1,233-1,251 tok/s at 4K; 958-969 at 32K | Lunar Lake Windows |
| Same, decode after 32K | none published; 25-28 plain | est. |
| Qwen 4 UD-IQ4_XS, plain | 25.4 tok/s; 22.6-22.9 | Lunar Lake Linux; Lunar Lake Windows |
| Qwen 4 UD-IQ3_S, plain | 26.6-28.1 tok/s | Lunar Lake Linux [corrected: earlier notes said IQ4_XS] |
| Qwen 4 UD-Q3_K_XL through the server, fast mode, MTP | 24.5 tok/s after 16K; first token 31.7 s | Lunar Lake (130V) Windows |
| Qwen3.6 on Linux | 37.1 plain; 60.3 MTP | elsewhere (Panther Lake) |
| Qwen3.6 accuracy | KL 0.004-0.008 | maker's laptop |

**At depth.** Nobody has measured Qwen3.6 generation after a long prompt on this chip. The maker's own depth table, rescaled, gives about 26.5 tok/s at 32K (est.). Expect server figures a little under bench-tool figures.

**Correctness and stability.** No user has reported wrong text from Qwen3.6 on Lunar Lake, and no hang appears in the readable Lunar Lake reports [confirmed]. Tool calls have never been tested on this chip. The main Linux risk is memory: the graphics driver can keep a stopped program's memory, so the next start gets a smaller cache or is refused. Three owners of 32 GB-class Linux machines hit this.

**Expectation on Nobara** (est.; sandboxed, pinned, 32K, fresh boot, mains power):

| Outcome | Chance |
|---|---|
| Works on the very first attempt | 40-45 % |
| Answers sensibly by the end of the first evening | 70-75 % |
| Plain decode at least 20 tok/s after 32K | 85 % |
| Plain decode at least 25 tok/s after 32K | 60-65 % |
| 32K prompt read at 800 tok/s or better | 75 % |
| At least 48 of 50 tool calls well formed | 75 % |
| Visibly wrong text | 2-4 % |
| GPU hang needing a reboot, first evening | 5-10 % |

## 5. Trust and safety

- **Binaries.** Since 28 November the release files are uploaded by the maintainer, not built by the public workflow, and are unsigned [corrected]. Nothing suggests tampering, but nobody can show the file matches the code. Build from source at the tag.
- **What the server exposes.** It binds 127.0.0.1:8090 with no password. By default any local program can use it to run shell commands. `--no-webui` leaves only the model API, `/health` and `/props` (`src/http.h:246-258`) [confirmed].
- **Telemetry.** None found in the Linux server or launcher, and no update check. This rests on a source search, not a network capture [unverified].
- **Containment.** A system service with a temporary user, no view of your home folder, only the GPU device and loopback networking. It passed a syntax check and has never been run with the engine. It should cost no speed (est., unmeasured).
- **Not covered.** Other services on 127.0.0.1 stay reachable. Your coding agent still runs the tool calls the model writes, so keep command approval on.

## 6. The console test runbook

Lines marked (generic) are ordinary Linux commands, not from the inferzero repository.

**Step 0. Preconditions and snapshot**
1. Use mains power and the highest power mode. Save your work.
2. Stop the daily model server and the bots, then reboot. Work over SSH with no game or desktop programs open.
3. Keep 40 GB free under `/var` (est.: about 16 GB per model file tested).
4. Record the state (generic):
```
mkdir -p ~/iz-test && cd ~/iz-test
uname -r; cat /etc/os-release; getenforce
rpm -qa | sort > rpm-before.txt
rpm -q intel-opencl intel-level-zero oneapi-level-zero
grep -E 'MemTotal|MemAvailable|GPUReclaim' /proc/meminfo
ls -l /dev/dri; df -h
journalctl -k -n 50 --no-pager | grep -iE 'xe|i915|gpu|drm'
```
MemAvailable should be 23 GiB or more (est.).

**Step 1. Install, pinned and contained**
1. Runtime packages. Fedora names are [unverified]: `intel-opencl`, `intel-level-zero`, `oneapi-level-zero`. Confirm with `dnf provides '*/libze_loader.so.1' '*/libOpenCL.so.1'`. The compiler must be g++ 13 or newer (`build.sh:20-22`); its Fedora package name: not found; see `build.sh:46`.
2. Make a throwaway account (generic): `sudo useradd -m iztest`, then `sudo -iu iztest`. If `/dev/dri/renderD*` is not open to all, first run `sudo usermod -aG render iztest` (`docs/install.md:41-45`).
3. As `iztest`:
```
git clone https://github.com/rizagp/inferzero && cd inferzero && git checkout 2026.12.23.02
git rev-parse HEAD     # must print 68b773e8d1b914e8875c266e58f9e11e30b192c3
./build.sh runz serverz
./zero-launcher.sh --check
```
Every `--check` line should say ok (`zero-launcher.sh:136-151`); its hints print apt commands only.
4. Back as yourself (generic): `sudo cp -a /home/iztest/inferzero /opt/inferzero`, then `sudo chown -R root:root /opt/inferzero`. Copy both model files to `/srv/models`, readable by all. If SELinux is enforcing, run `sudo restorecon -R /opt/inferzero`.
5. Write `/etc/systemd/system/inferzero.service`:
```
[Service]
DynamicUser=yes
StateDirectory=inferzero
WorkingDirectory=/opt/inferzero
Environment=HOME=/var/lib/inferzero ARC_DATA_DIR=/var/lib/inferzero XDG_CACHE_HOME=/var/lib/inferzero/cache INFERZERO_NO_WEBUI=1
ExecStart=/opt/inferzero/bin/serverz -m /srv/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --host 127.0.0.1 --port 8090 --ctx 32768 --no-webui --no-terminal --no-web-tools --no-swap --no-mmproj --alias qwen36
SupplementaryGroups=render
DevicePolicy=closed
DeviceAllow=char-drm rw
ProtectHome=yes
ProtectSystem=strict
PrivateTmp=yes
NoNewPrivileges=yes
CapabilityBoundingSet=
RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK
IPAddressDeny=any
IPAddressAllow=localhost
RestrictNamespaces=yes
RestrictSUIDSGID=yes
LockPersonality=yes
ProtectKernelModules=yes
ProtectKernelTunables=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectProc=invisible
SystemCallArchitectures=native
SystemCallFilter=@system-service
SystemCallErrorNumber=EPERM
InaccessiblePaths=-/mnt -/media -/run/media
OOMScoreAdjust=1000
Restart=no
```
Server options are from `tools/server.cpp:1274-1297, 1346-1459` [confirmed]. Do not add `PrivateDevices=yes` or `ProcSubset=pid`. Run `systemd-analyze verify` on the file, then `sudo systemctl daemon-reload` (generic). If the start fails, remove `SystemCallFilter` first.

**Step 2. llama.cpp first**
Start your rebuilt llama.cpp server on the same file at 32K. The start line below is the one from `issues/specialized-engines-lunar-lake-2026-12-23.md` section 6 (added by the session lead; it was outside this research run):
```
./build/bin/llama-server -m /srv/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -ngl 99 -c 32768 --jinja --host 127.0.0.1 --port 8080
```
Then:
```
python3 scripts/engine_bench.py --base-url http://127.0.0.1:PORT/v1 --model MODEL_ID --label llamacpp --corpus ~/llm-scaler --sizes 500,8000,32000 --max-tokens 400 --tool-turns 50 --out results-llamacpp.jsonl
```
Stop llama.cpp and reboot.

**Step 3. inferzero, plain**
1. Check MemAvailable again, then `sudo systemctl start inferzero` and follow `sudo journalctl -u inferzero -f` (generic). The first start compiles GPU code and writes the 16 GB experts file; allow several minutes.
2. When `curl -s http://127.0.0.1:8090/health` answers, save `curl -s http://127.0.0.1:8090/props > props-plain.json`. `"drafter"` must read `none` (`tools/server.cpp:517`).
3. Run the same benchmark with `--base-url http://127.0.0.1:8090/v1 --model qwen36 --label inferzero-plain --out results-inferzero-plain.jsonl`. Run `ss -tnp` once while it works.

**Step 4. MTP**
Stop the service. In `ExecStart`, point `-m` at the MTP file and append `--mtp --draft mtp` (`tools/server.cpp:1409, 1417-1423`). Reload and start; `/props` must show `"drafter": "mtp"`. Run the benchmark with `--label inferzero-mtp --out results-inferzero-mtp.jsonl`. Then send three prompts at temperature 0 to the MTP file started with and without `--mtp`; the text should be identical. DFlash2 is for a later day and must be written `--mtp --dflash DIR --draft dflash`, because `--draft mtp` cancels `--dflash` [corrected].

**What to read in the logs**
- The `loaded in ... | ctx | chunk | GPU x GiB | weights` line (`docs/logging.md:77-87`).
- The `expert cache` line: it should show 100 %. Less means memory was still held; reboot before measuring.
- The `XMX speed check` line: a fallback to DP4a costs about 15 % of prompt speed.
- The per-request line with prompt and generation tok/s and accepted drafts.
- `/props` `memory`, and `/health` `n_ctx` and `fit`. `/metrics` answers 404 under `--no-webui`.

**Pass marks**
- Plain decode after 8K: at least 25 tok/s and at least 1.25 times the rebuilt llama.cpp.
- At least 20 tok/s after 32K.
- First token on a cold 32K prompt within 45 s.
- 50 well-formed tool-call turns.
- Memory at or under 21 GiB.
- No GPU reset in the kernel log.

**Stop rules**
- The service exits with code 3 or 4, or the kernel log shows a GPU reset: stop, save the logs, reboot. Do not push on with `ARC_IGNORE_HANG=1` or `runz --clear-hang`.
- MemAvailable falls under about 2 GiB, or SSH becomes sluggish: stop the service.
- Garbled text, or drafted text that differs from plain at temperature 0: stop and keep both outputs.
- Never use `--host 0.0.0.0` or `ARC_IGPU_RAM_CHECK=0`.

**Clean removal** (generic)
```
sudo systemctl stop inferzero
sudo rm /etc/systemd/system/inferzero.service && sudo systemctl daemon-reload
sudo rm -rf /opt/inferzero /var/lib/inferzero /var/lib/private/inferzero
sudo userdel -r iztest
```
Delete the model copies in `/srv/models`. Compare `rpm -qa | sort` with `rpm-before.txt` and remove only packages this test added. Reboot, then restart your usual server.

## 7. What to send back

- The three `results-*.jsonl` files.
- Everything printed in Step 0, plus `rpm-before.txt`.
- The `git rev-parse HEAD` line and the full `./zero-launcher.sh --check` output.
- The `/props` and `/health` output after each start.
- `sudo journalctl -u inferzero` for each run, and the `journalctl -k` extract taken after each run.
- The exact `ExecStart` lines used, any unit option you removed, and the power mode.
- The temperature-0 answers with and without MTP, and the `ss -tnp` output.

## 8. What could not be verified

- Any Qwen3.6 result on this chip under Linux, any Nobara report, and any decode speed after 16K or 32K on a 140V.
- Fedora 43 / Nobara package names and Intel runtime version. Two search readings disagree (26.18 against 25.31-25.35); inferzero has no recorded Linux run on a 25.x runtime.
- Whether Nobara enforces SELinux, and whether the service unit starts with Intel's runtime under its filters.
- Tool-call reliability for Qwen3.6 on Lunar Lake, and the effect of the handheld's power limits.
- The licence of the DFlash2 drafter.
- 31 collapsed comments in inferzero issue #128, including the source of the 32.8-33.1 tok/s Linux MTP figure.
- Any Strata run on Lunar Lake under Linux, and the 2-bit file sizes, which come from one tester's fork notes.
- Whether `scripts/engine_bench.py` appends to its output file; the runbook uses one file per run for that reason.
