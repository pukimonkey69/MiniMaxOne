"""One shared Lab pack per Super Sampler expansion, built with its video VAE."""
import json
import sys

import nodes as comfy_nodes
from comfy_api.latest import io
from .nodes import CATEGORY, REFMOD, dependencies

BUILD_ID = "MiniMaxOneBuildRefInventory"
OUTFIT_ID = "OutfitRefMod"
CREATE_ID = "H3RefModLabCreate"
COMBINE_ID = "H3RefModLabCombineV2"


def _subject(text):
    # The installed sidecar parser has already checked the heading sequence.
    lines = text.decode("utf-8-sig").splitlines()
    subject = "\n".join(lines[lines.index("SUBJECT NAME") + 1:lines.index("DESCRIPTION")]).strip()
    if (not subject or len(subject) > 100 or not subject.isprintable()
            or subject.casefold().startswith("use the exact subject name")):
        return None
    return subject


class MiniMaxOneBuildRefInventory(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=BUILD_ID, display_name="Build MiniMax One Reference Inventory",
                         category=CATEGORY, is_dev_only=True,
                         inputs=[io.Vae.Input("vae"), io.String.Input("manifest", force_input=True)],
                         outputs=[REFMOD.Output()])

    @classmethod
    def execute(cls, vae, manifest):
        data = json.loads(manifest)
        _, _, planner, _, _ = dependencies(require_lab=True)
        library = planner.ref_inventory
        if data.get('version') == 2:
            return _build_selected(library, vae, data)
        value = library.inventory(data)
        stamps = data["stamps"]
        registry = comfy_nodes.NODE_CLASS_MAPPINGS
        outfit = registry[OUTFIT_ID]
        parse = sys.modules[outfit.__module__].parse_sidecar
        combine = registry[COMBINE_ID]
        entries = {}
        ordinal = 0
        for i, row in enumerate(value["loadouts"], 1):
            sources = []
            for slot, path in row.items():
                try:
                    image, text = library.load_pair(path, stamps[ordinal])
                    metadata = parse(text)
                    sources.append((slot, path, image, metadata, _subject(text)))
                except (IndexError, KeyError, OSError, ValueError, RuntimeError) as exc:
                    detail = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
                    raise ValueError(f"Ref Inventory loadout {i} {slot}: {path!r}: {detail}") from exc
                ordinal += 1
            # A meaningful head name wins because slots share the wearer's
            # identity. Otherwise use the first real sidecar name or a label
            # distinct from the fallback for every other loadout.
            subject = next((name for _, _, _, _, name in sources if name), f"Subject {i}")
            for slot, path, image, metadata, _ in sources:
                try:
                    pack = outfit().create_refmod(
                        vae=vae, selected_path=str(image), metadata_path=str(image),
                        subject_name=subject, description=metadata["description"],
                        retention_details=metadata["retention_details"],
                        retention_strategy=metadata["retention_strategy"], max_edge=960, max_tokens=8192,
                    )[0]
                except (OSError, ValueError, RuntimeError) as exc:
                    detail = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
                    raise ValueError(f"Ref Inventory loadout {i} {slot}: {path!r}: {detail}") from exc
                entries[f"refmod_{len(entries) + 1}"] = pack
        if not entries or library.snapshot(value) != stamps:
            raise ValueError("Ref Inventory files changed during encoding; queue again.")
        return io.NodeOutput(combine.execute(refmods=entries).result[0])


def manifests(library, value, finite, cache_mb=0):
    """Compile effective, ordered packs; never load disabled or unassigned images."""
    if not value.get('enabled', True):
        return {}
    count = int(finite['segment_count'])
    if value['version'] == 1:
        if not any(value['loadouts']):
            return {}
        pack = {'refInventory': value, 'stamps': library.snapshot(value)}
        return dict.fromkeys(range(1, count+1), pack)
    packs, seen = {}, {}
    plans = finite.get('segment_plans') or []
    for number in range(1, count+1):
        items = library.selected(value, number)
        if not items:
            continue
        timeline = plans[number-1]['timeline'] if number <= len(plans) else {}
        others = len(timeline.get('images') or []) + ('frame_reference' in (finite.get('source_plan') or {}))
        if len(items) + others > 9:
            raise ValueError(f'Seg {number}: {len(items)} inventory + {others} timeline/connected images exceed 9. Disable or unassign some references.')
        stamps = []
        for item in items:
            key = item['path'], item['legacy']
            if key not in seen:
                seen[key] = library.file_stamp(item)
            stamps.append(seen[key])
        packs[number] = dict(version=2, items=items, stamps=stamps, cacheMB=cache_mb)
    return packs


def _build_selected(library, vae, data):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from ..planner.one_media import cached_vae
    registry = comfy_nodes.NODE_CLASS_MAPPINGS
    create = registry[CREATE_ID]
    vae = cached_vae(vae, data.get('cacheMB', 0))
    items, stamps = data['items'], data['stamps']
    if not 1 <= len(items) <= 9 or len(stamps) != len(items):
        raise ValueError('Invalid inventory manifest length')
    entries = {}
    for i, (row, stamp) in enumerate(zip(items, stamps), 1):
        if library.file_stamp(row) != stamp:
            raise ValueError('Inventory image changed after planning. Queue again.')
        path = library.input_image(row['path'])
        with Image.open(path) as src:
            if src.format not in library.FORMATS or src.width * src.height > 64_000_000:
                raise ValueError(f'Unsupported reference format or size: {row["path"]}')
            rgb = ImageOps.exif_transpose(src).convert('RGB')
            rgb.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
            image = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0).unsqueeze(0)
        metadata = {}
        if 'sidecar_sha256' in stamp and OUTFIT_ID in registry:
            parse = sys.modules[registry[OUTFIT_ID].__module__].parse_sidecar
            metadata = parse(library._read(path.with_suffix('.txt'), library.MAX_SIDECAR_BYTES))
        pack = create.execute(vae=vae, images=image, subject_name=row['subject'],
                              description=row['description'] or metadata.get('description') or row['category'],
                              retention_strategy=metadata.get('retention_strategy', 'unspecified'),
                              retention_details=metadata.get('retention_details', ''),
                              max_edge=960, max_tokens=8192).result[0]
        if library.file_stamp(row) != stamp:
            raise ValueError('Inventory image changed during encoding. Queue again.')
        entries[f'refmod_{i}'] = pack
    return io.NodeOutput(registry[COMBINE_ID].execute(refmods=entries).result[0])
