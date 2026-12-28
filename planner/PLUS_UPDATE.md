# TimelineDirector Plus — upstream merge

Upstream: Songssx/ComfyUI-MiniMaxH3-TimelineDirector
Pinned commit: 050226d37d25e20d878b47bdf92c8f912afccdaa (2026-10-21).
Three-way base: a81f13b8af4a162467cec4dc377f40b7354d7ffc.

## Preserved Plus features
- Per-segment JSON LoRA assignments and 12 LoraManager LORA_STACK sockets.
- Checkpoint save/resume, custom save directory, compatibility and path checks.
- The checkpoint implementation was retained byte-for-byte.
- All 24 pre-update node socket layouts were compared and preserved.

## Added upstream features
- Per-video reference width and height controls.
- Frame eviction after segment merge and optional FP16 merged storage.
- Separate low-memory encoded-video sampler and example workflow.
- Image/audio deletion UI fixes and upstream per-segment prompt interface.

Important: the NEW upstream low-memory sampler is a separate node. It does not expose the Plus LoRA/checkpoint controls. Continue using MiniMax H3 Finite Segment Sampler for those Plus features. No existing workflow was migrated to the new sampler.

## Verification
CPU-only smoke tests exercise planning, graph expansion (including LoRA routing), drift control, latent guides, presets, localization, timeline segments, playable checkpoint MP4 creation, AV tensor round-trip, resume graph and failure guards. Media pipeline tested with generated color/sine fixtures, not diffusion output. JavaScript geometry test and syntax checks passed. No model generation was performed.

Small test fixes: mock compatibility for the fake upscaler in the structural timeline test; translate the upstream hard-coded low-memory display name into English so the existing localization smoke test passes. Node identifiers unchanged.

Backup and merge evidence:


ComfyUI must be restarted and the browser hard-refreshed before the updated backend/frontend are active. Live registration and real GPU generation remain unverified until then.

## H3 2D latent-upscaler integration

- Adds automatic 2D/3D architecture dispatch with strict state-dict loading, meta initialization and the existing CoreModelPatcher/offload lifecycle. The LBH-123-AI 2D inference backbone is pinned to f34cadb19f10fee7e36091b690cac39b4eb40573; its MIT notice is retained in selflift_runtime/LICENSE_H3_2D_UPSTREAM.txt.
- Material Planner adds a serialized `secondPassSharpness` control (1–6, default 1). Finite sampler expansion and the separate encoded-video sampler route it to the appended optional SelfLift `upscaler_sharpness` input. Existing input/output order and old workflow defaults remain intact; 3D ignores the tier.
- 2D chunking uses its full temporal receptive radius and real neighboring frames. Continuation lifting retains real low-resolution predecessor halos, including the established 3D boundary handling. No audio, per-segment LoRA or durable checkpoint implementation was replaced.
- Verified the real 2D FP16 checkpoint via a CPU strict load/patcher construction, plus exact key/shape mapping of the existing 3D FP16 checkpoint. Tiny CPU forward tests cover both backbones, tier changes, full-vs-chunked 2D outputs and continuation left-context ownership. No full-size model forward or GPU inference was performed.
- Nine Python test groups passed, including finite expansion/LoRA routing, checkpoint AV/MP4/resume, drift control, latent guide, localization and text-to-video. Two old tests (smoke_timeline_segments.py and smoke_presets.py) still fail because they unpack the current planner's outputs into three values; the identical failures were reproduced on the untouched backup. JS syntax, segment geometry and new state serialization tests passed.
- Backup and verification artifacts: ``. Original files are under `backup/`; tests, baseline evidence and deployment hashes are recorded alongside it.
- No restart, workflow queue or GPU render was authorized or performed. Restart ComfyUI and hard-refresh the browser separately to activate the updated Python/frontend. Live post-restart registration and visual quality/VRAM remain unverified.
