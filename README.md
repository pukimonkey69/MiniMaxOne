# MiniMax One 2.0 — local integrated build

A ComfyUI custom node pack for MiniMax H3: timeline planning, finite segment sampling, reference inventory, clip bin and long takes.

## Install

Clone into `ComfyUI/custom_nodes/MiniMaxOne` and restart ComfyUI. Ref Inventory and RefMod projects also need H3 RefMods Lab. Models are not included.

## Credits and license

GPL-3.0 (see [LICENSE](LICENSE)). Built on:

- [ComfyUI-MiniMaxH3-TimelineDirector](https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector) by Songssx (GPL-3.0)
- [PrefixStream](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream) by knoic (MIT)
- [comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift) by facok, adapted
- [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) by LBH-123-AI (MIT)
- KJNodes live preview code (GPL-3.0)

## Choose a workflow

**Prompt Injector:** Connect **MiniMax One · Prompt Injector** to the Material Planner's **Prompt Injection** input and pick a segment. Switch a saved preset **On** to show and use its text, or switch it **Off** to return to your typed draft. One preset can be active at a time. Use **Save as preset** to choose or create a category, **Edit** to change a saved name or prompt, and the hover handle (drag or press Up/Down) to reorder within its category. **Fit all** grows the node instead of scrolling a long list. The library lives in `custom_prompts/presets.json`; existing `.txt` presets remain available under **Uncategorized**, and editing one in the node leaves the original file intact. Refresh after changing files outside the node. The override takes effect at queue time on the **Segment Plan** used by Super Sampler; it does not rewrite the planner's visible text or an external encoder's separate Prompt input. Other segments keep their own prompts or inherit the existing Global Prompt if blank.

**Existing workflows:** New settings default to Original + Per segment, with no Storyboard or Tela jobs. Back up your graph before saving changes. KJNodes is required only for the planner MODEL live-preview route: to test without it, connect UNETLoader directly to Super Sampler MODEL and leave the planner MODEL input empty. Retain H3 RefMods Lab for RefMod projects.

**Long take:** Use local planner segments and Single Pass. In Super Sampler → Advanced → PrefixStream, start with Native + Continuous AV and a 22-frame overlap. Use Fixed shot for a stable composition, Moving camera for a changing viewpoint. Original + Continuous AV keeps the previous sampling method while changing the final decode. Use a zero overlap for a cut, otherwise 5, 22, 39, … (5 + 17k) frames. Adjacent clips must fit the overlap and add new frames. No one-frame or FL2VA continuation, raw segment MP4 export, SelfLift or Eros with PrefixStream. Existing locked or silent timeline audio is preserved. Continuous video decoding can increase peak memory; test a short chain first. Changing only decode is compatible with segment RAM reuse. Never assume a locked take was regenerated.

**Branching:** Start with a single unpadded window (e.g. 56 or 73 frames), generated audio, Segment RAM off, one directly connected sampler. Use Single Pass with a PrefixStream preset, or SelfLift with Original (Off) + Per segment. Click Storyboard on the planner and confirm once. This adds a Clip Bin Tree Picker and Saver; queueing archives takes on disk under ComfyUI output. Keep Save Video connected for the MP4. Use a unique project, select a parent and set Parent overlap before continuing. SelfLift can continue only from the end of a take with saved SelfLift state; older Single Pass takes remain usable in Single Pass. The parent must have matching dimensions. Continuations return only the new frames/audio; the saved latent includes the overlap. Use the separate Clip Bin Lineage Decode node for full-chain export. Deleting a Clip Bin asset can delete files. Storyboard and multi-window timeline are alternative modes, not automatically mirrored. Use only a trusted local ComfyUI on loopback. Disable standalone PrefixStream to prevent registration conflicts.

**Dialogue timing:** For small timing corrections after sampling, connect Merged Audio → MiniMax One · Audio Timing → Create Video (audio), and Merged Frames → Create Video (images). Set 24 fps and connect Create Video to Save Video instead of using the sampler’s Finished Video output. Negative offsets advance sound; positive offsets delay it. Start at zero and inspect each take. This trims one end and inserts silence at the other. It cannot change mouth shapes or correct time-varying drift. Keep the unadjusted take.

**Optional Tela:** See [adapter setup and limitations](tela/README.md). Connect Tela Segment Request to Tela Local Render for direct CLI inference with LoRA Manager, or Tela Render & Save for HTTP. No native binary bundled. Not a substitute for the RefMod or continuous latent path.

**Source:** Bundles and adapts [knoic PrefixStream](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream/tree/933c6ce80df45181712180a56178783b3aa53bcf) under its [MIT license](prefixstream/LICENSE). Original IDs are retained. The local adapter adds guarded routes, namespaced browser integration and sampler graph wiring.

**2.0 rollback:** Close ComfyUI. Rename MiniMaxOne to MiniMaxOne-v2.disabled and restore the pre-update MiniMaxOne-pre20.disabled directory to MiniMaxOne if using the local upgrade, or restore your own backup. Restart and hard-refresh. Open a pre-update workflow. The legacy instructions below are for reverting further, to the original separate packs.

Start ComfyUI, hard refresh the browser (Ctrl+F5), and open an existing workflow. If creating a new workflow, connect Material Planner → Segment Plan to Super Sampler → Finite Segment Plan. For live previews, route the loaded model through the planner's MODEL output to the sampler. Existing node identifiers and legacy sockets were retained.

## First run

- Save a copy of the workflow before editing. The older planner does not understand v2 inventories. Keep the two original node packages disabled while the integrated package is active.
- Material Planner: click a ratio and orientation, adjust MP or manually supply dimensions. Select Seg tabs below the timeline. Main and Advanced share the timeline and prompt. Adjusting one seam can move all later segments. The first segment starts at 0. Overlaps snap to valid H3 frame counts.
- Clip Bin: turn it on at the bottom of Material Planner (Main). Every run then saves its clip, with sound, RTX and grain, and continues from the clip selected in the tree. Use one unpadded segment, Segment RAM off, and Single Pass with a PrefixStream preset or SelfLift with Original / Per segment. **Queue clips** queues several runs that follow each other. **Join clips** writes the chain up to the selected clip to output/MMH/Chain_*.mp4 without rendering; clips with different video settings are re-encoded. **Clear All** permanently deletes the clips of the selected project only, after a confirmation, and is refused while anything is rendering or queued. The separate Tree Picker, Saver and Lineage Decode nodes still work; do not connect a Tree Picker while the planner's Clip Bin is on.
- Ref Inventory: add a character, then **+ Upload**, **Browse** (filter by folder in input/Characters) or drop files on a category. Uploads go to input/Characters/MiniMaxOne. Each card shows the `<Picture N>` number that image has in the current segment, or why it is unused; Image Bin pictures and a connected First Frame + Reference image are numbered first. Click the segment numbers on a card to choose where it is used. Click a thumbnail to enlarge, describe, reorder or remove it; tick several for bulk actions. **Large view** opens the whole inventory. Removing never deletes a file. All includes future segments. Ref2VA allows nine pictures per segment in total. Keep the original H3 RefMods Lab installed; unchanged v1 inventories also use Astra Outfit Library. Enable Include saved instructions to use descriptions in the prompt. Old v1 data migrates on content edits.
- Seeds: empty inherits the sampler seed. Explore seeds opens the connected sampler's visual explorer. Candidate buttons submit real ComfyUI jobs, not instant approximations. Start with one. Necessary earlier segments may resample; previews are silent sampled filmstrips before RTX/grain and do not save files. Use a fixed global seed for reproducible continuation. Apply writes only the target segment seed. It does not preserve the candidate latent. Use local planner windows and a direct connection, not wired preset or Prompt Index. Stop prevents later jobs; it does not interrupt an already running job.
- Super Sampler: Auto is an explicit one-click action on compatible recognized bases. Custom opens manual controls. Save current stores a compatible schedule in workflow properties. No automatic changes on workflow load. Draft/Balanced/Quality step shortcuts require a recognized Turbo v4-600 EMA chain with the matching external sampler, simple schedule and denoise 1. No automatic downloads or LoRA insertion.

## Temporary RAM reuse

Planner → Advanced → RAM cache & regeneration. Off by default. Reference MiB (0–4096) bounds a shared CPU cache for independent VAE encodings, not prompt conditioning. It still loads and hashes sources. Setting zero and executing disables it. Segment RAM (1–16 GiB global LRU) retains the most recent sampled latent per segment, not a version archive. These are separate budgets. The application cannot control OS paging. No new disk cache or automatic disk checkpoints. Explicit input uploads, normal ComfyUI outputs, and existing optional exporters still use files.

1. Select Single Pass or SelfLift. Disable raw segment export and disconnect legacy SeedSeek. Enable Segment RAM, choose All unlocked, and render the full video once. Wait until it finishes.
2. Edit one segment. Choose Only this to keep all other compatible takes, or From here to regenerate the dependent tail. Queue normally. A lock keeps a compatible previous take, not a frozen UI. Changed material, model, schedule, geometry, prior eviction or restarting ComfyUI may invalidate it. If missing, unlock and rebuild using All unlocked. The decoder and join still run. Inspect seams when only one take is replaced.
3. Clear segment takes to discard this planner's retained latents. Restarts clear all RAM data. Eros and legacy seed commands do not support partial reuse.

## FL2VA

**One image as guide and reference:** Connect **MiniMax One · FL2VA** or **MiniMax One · Image Loader** to the planner's **FL2VA** socket. Set **Image Use → First Frame + Reference**, select a **Ref2VA checkpoint**, and use Super Sampler **Single Pass or SelfLift**. In a single segment it also works with PrefixStream and Clip Bin: continued clips open from the previous clip and keep the picture as a reference. With several segments, leave both off. Replace the source image upstream whenever needed; the planner's Image Bin is not modified. The image is appended after existing Image Bin pictures in each segment; it also guides the first frame of the opening segment. An optional Last Frame guides only the final frame. Leave the planner's local FL2VA endpoint uploads empty in this mode. Leave **Image Use → FL2VA** for the original behavior and an FL2VA checkpoint.

**Image Loader:** paste a path or click **Browse**, then choose Crop, Pad or Stretch. The opening frame is fitted to the planner's video size; in First Frame + Reference mode the reference stays the whole picture. A custom size only affects the Image output. Use the FL2VA node when you need a Last Frame.

Use an FL2VA checkpoint. Either a connected FL2VA node or a local endpoint activates native keyframe mode for the entire plan and bypasses Ref Inventory, RefMod and RefPacks. Local endpoints override outer connected endpoints. Set overlap to zero before an explicit first frame on a later segment. Native, centre crop and fit/pad are available. The optional opening strip shows frames 1, 2, 5, 12 and 24 from merged frames before grain. It does not replace frames. Persistent identity guidance in Ref2VA uses the same enabled reference images across segments. No experimental hybrid checkpoint switching, biometric drift detection, artificial stabilisation or masked face refinement is enabled.

## Rollback

Stop ComfyUI. In custom_nodes rename MiniMaxOne to MiniMaxOne.disabled, then remove the .disabled suffix from ComfyUI-MiniMaxH3-TimelineDirector-Plus and ComfyUI-H3-RefMod-Segments. If desired also restore ComfyUI-H3-ShotBuilder and ComfyUI-H3-MotionLibrary. Restart ComfyUI and hard refresh. Reopen the original workflow copy. Do not enable both generations at once.
