# H3 RefMod Segments: simplified finite sampler

Installed integration package. Source updates take effect on the next normal ComfyUI restart; this task does not restart or hot-reload the running process.

## Optional permanent segment MP4 export

Add **H3 RefMod Segment MP4 Save Settings** (`H3RefModSegmentsMP4SaveSettings`) from `MiniMax H3/RefMod Segments`, then connect its output to the sampler's optional **segment_save** input. Both sockets use `H3_SEGMENT_MP4_SAVE_SETTINGS`.

- **Disconnected = no saving**, even if an old workflow/API supplies `save_segment_mp4s=True`.
- Connected with **enabled=true** (default) saves each raw segment; **enabled=false** preserves the no-save graph/results.
- Settings node **prefix** defaults to `h3_segments`, a relative directory under ComfyUI output. Malformed configs (including extra keys, non-boolean enabled values and unsafe paths) are rejected even when disabled.
- The sampler no longer has inline `save_segment_mp4s` or `segment_mp4_prefix` widgets; old kwargs are inert. MODEL/RefMod connections, seed metadata and all five output types/orders remain unchanged.

### Saved-workflow frontend migration

`WEB_DIRECTORY = "./web"` exports `web/segment_sampler_migration.js`. It targets only `H3RefModSegmentsFiniteSampler`: creation/configuration removes legacy Segment 1–12 LoRA Stack sockets with LiteGraph `removeInput`, disconnecting their links and reindexing retained target slots. It also removes obsolete converted save/checkpoint inputs/widgets, drops only the old serialized save-widget tail (preserving seed/control-after-generate/other existing values), restores user sizing, and adds `segment_save` when old input lists lack it. Ordinary upstream MODEL LoRAs, RefMod links and all other node classes are untouched. No settings node is automatically created and no old workflow automatically enables saving. Save the migrated workflow after activation to retain its cleaned layout. Activation needs the next normal restart and frontend refresh; no restart or browser manipulation was performed.

Enabled runs save to `<ComfyUI output>/<prefix>/run_<unique id>/segment_001.mp4`, etc. Absolute paths, traversal, invalid Windows names and paths resolving outside output are rejected. Each execution reserves its own directory. Files use ComfyUI's native `VideoFromComponents`: H.264 video, AAC audio, native H3 24 fps. No latent `.safetensors` or `.pt` checkpoint files are written.

**Each file contains the full raw decoded segment INCLUDING its opening overlap**, not finalized/merged frames. Corresponding audio comes from the real locked-source slice, silent slice, or raw generated decode according to the existing audio policy. Native encoding limits audio to raw video duration. Naively concatenating files duplicates overlap; a final raw segment may also include a tail trimmed from the combined output. Combined frames/audio remain unchanged.

Each MP4 is encoded to a unique temporary MP4 and renamed after successful completion. Saving errors fail the job rather than report success. A passthrough dependency gates the next segment's continuation/sampling on the previous completed save, even for zero-overlap seams. Earlier completed MP4s survive later sampling failure. Final latent output waits for the last save but returns the original latent value. Sampling Status reports actual completed paths. Internal output node `H3RefModSegmentsSaveMP4` and collector `H3RefModSegmentsMP4Status` are registered in this pack. Disabled export preserves previous graph/results exactly.

### Installed-artifact verification

```bash
'python' 'test_mp4_cpu.py'
node 'test_migration.mjs'
```

CPU-only tests cover settings schema/defaults, optional/disabled/enabled configurations, malformed configs, inert legacy kwargs, disabled graph/result parity, enabled dependency barriers, generated/locked/silent audio wiring, prefix security, tiny real native MP4 exports, ffprobe frame/audio verification, real PromptExecutor save-before-intentional-later-failure, reference/continuity regressions, and unchanged dependency files. Node.js mock tests cover exact node scope, legacy socket/link removal/reindexing, widget values, sizing and idempotency. Evidence/backup: ``. No model weights, diffusion render, browser action, server startup or restart is performed. Mock tests do not establish live browser behavior or real-model quality. A running process keeps old imported classes until its next normal restart/frontend refresh.

The remaining sections describe prior simplified-sampler work. Historical staging/test paths, counts, migration limitations and installation statements below are not the current update report; the installed-artifact section above supersedes them.

## Removed features

Only `H3RefModSegmentsFiniteSampler` changes. Removed sockets `segment_1_lora_stack` through `segment_12_lora_stack` and widgets `save_segments`, `checkpoint_prefix`, `resume_checkpoint`, `save_directory`. Legacy kwargs for those controls, including `checkpoint_context`, are ignored. Arbitrary kwargs are not forwarded. Supported inputs are explicit, so upstream defaults select no stacks, saves or resume. Every expansion starts with completed=0 and one encoder per segment. The unreferenced checkpoint identity helper/imports were removed.

Ordinary LoRAs applied to the upstream MODEL remain usable: connect the already-patched MODEL normally. Ordinary LoRA loaders and the separate upstream finite sampler are unchanged. Old workflows need review for removed controls after activation; browser migration is not tested here.

## Connections and unchanged behavior

Category: `MiniMax H3/RefMod Segments`. Connect Material Planner's **Segment Plan** (third output, index 2), not Material Plan, to `finite_plan`. Connect MODEL, CLIP, visual VAE, audio VAE, SAMPLER and SIGMAS normally. Native widget metadata/defaults/order, including seed control-after-generate, remain unchanged.

Remaining input order: `model`, `clip`, `vae`, `audio_vae`, `finite_plan`, `sampler`, `sigmas`, `seed`, `continue_audio_latent`, `ref_image_size`, `refmod`, `include_saved_instructions`, `max_reference_tokens`.

Connect one optional combined RefMod pack for every segment. Individual segment prompts/materials remain supported; when Global Prompt is empty, fill every segment prompt. Do not also Apply or Text Encode the same pack separately. `include_saved_instructions` defaults false. Enable only when saved descriptions/retention should enter conditioning; competing manual sections remain rejected. `max_reference_tokens` defaults 8192 per segment for combined timeline/saved DiT references; zero disables it. Guides, target latents and Qwen tokens are excluded. Combined budget validation happens after timeline encoding, not before its cost.

All five outputs retain their exact schema/order:

| Index | Name | Type |
| --- | --- | --- |
| 0 | Last Sampled Latent | LATENT |
| 1 | Merged Frames | IMAGE |
| 2 | Merged Audio | AUDIO |
| 3 | Sampling Status | STRING |
| 4 | Final Prompts / Reference Maps | STRING |

The fifth output collects the same existing encoders' actual Reference Map (encoder output 4) and Final Prompt (encoder output 5), in numeric segment order, preserving exact whitespace/Unicode. One text collector adds no CLIP/VAE calls or sampling. This is a runtime output, not a model-free preview button. Do not queue a sampler merely to inspect text unless generation is intended.

Standalone Plan Encoder and internal Exact Prompt Map Aggregate implementations are unchanged. The collector's legacy completed-boundary formatting remains harmless; this adapter always supplies completed=0.

Timeline references precede saved references with independent Picture/Audio/Video numbering. The CLIP bridge presents saved media once, optionally inserts saved instructions with correct numbering, then saved latents attach once per conditioning entry without re-encoding. Guides, unrelated conditioning metadata, duplicate-attachment rejection, zero-strength behavior and reference budgets remain intact. One shared pack is supported, not per-segment packs.

Continuation, guide handling, Drift-Control, fixed/muted audio policy, two-stage sampling, decoding, overlap trimming and audio joins remain original graph nodes. Runtime delegates to registered dependencies without duplicate imports/routes or global monkey-patches. Required enabled dependency folders: `ComfyUI-MiniMaxH3-TimelineDirector-Plus` and `ComfyUI-H3-RefMods-Lab`.

## CPU regression

```bash
'python' 'test_simplified_cpu.py'
```

The runner sets `H3_PREVIEW_PACKAGE` to this development package and reuses `test_cpu.py` with real installed ComfyUI/dependency implementations. Model calls use synthetic CPU CLIP/VAE doubles. No server, model weights, GPU execution or diffusion is started. Synthetic media and preview text stay inside this task's workspace.

Coverage: absent removed names, exact remaining schema metadata/order, all five output schemas, entire default graph and all results versus the current installed pre-removal adapter (graph IDs alone normalized), RefMod options, legacy kwargs/hidden-IO tolerance, no checkpoint/LoRA nodes, normal encoder count, two-stage parity, syntax, reference injection, continuity/audio policies, media decoding, budget/conflict checks, and real CPU PromptExecutor encoder/collector execution. The latter compares cached encoder outputs verbatim and verifies three prompt builds, CLIP calls and timeline-picture VAE calls.

Applicable old tests selected: `test_cpu.Tests` 01 through 09; `test_prompt_preview_cpu.PreviewTests` 23, 24, 25, 26, 27, 30, 31.

Expected old-suite incompatibilities, excluded rather than called regressions:

- `test_cpu` test 10 requires removed per-segment LoRA support. Its unrelated two-stage behavior has a dedicated replacement.
- `test_cpu` test 11 checks a historical source-hash manifest. This runner instead hashes current installed integration/dependency Python/JavaScript/Markdown before and after the entire suite.
- Preview test 21 expects the old full schema; test 22 includes enabled saves; tests 28/29 expect partial/full resume. These contradict removal. Default first-four/fifth graph/result parity has a dedicated replacement.
- Historical ResumeTests imported by the preview module are not run. No upstream checkpoint implementation changed.

Actual run: **23 tests passed, DEVICE cpu; 55 installed integration/dependency source files unchanged**. Evidence: `simplified-sampler/test_output.log`, `simplified-sampler/preview_exact_output.txt`. Baseline comparisons read the currently installed pre-removal adapter: run before replacing it.

## Staging and limits

Development package: `ComfyUI-H3-RefMod-Segments`.
Runtime files: `__init__.py`, `nodes.py`, `README.md`.

No installation, restart or live workflow mutation. Parent handles backups, review and later authorized installation. Activation needs normal ComfyUI restart/frontend refresh. CPU tests do not establish browser interactions, real-model fidelity or diffusion quality. This integration changes H3 conditioning, not an upstream prompt-writing LLM's media bundle.
