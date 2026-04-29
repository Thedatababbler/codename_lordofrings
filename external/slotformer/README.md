# SlotFormer pretrained bundle (local copy)

Downloaded from the official SlotFormer Google Drive folder referenced in
`pairlab/SlotFormer` docs (`pretrained.zip`).

- **Archive:** `pretrained.zip` (~352 MB compressed, ~420 MB uncompressed)
- **Extracted to:** `external/slotformer/pretrained/`

## Contents (examples)

- `pretrained/savi_obj3d_params/model_40.pth` — SAVi weights trained on OBJ3D
- `pretrained/stosavi_clevrer_params/model_12.pth` — STO-SAVi on CLEVRER
- `pretrained/slotformer_*` — SlotFormer dynamics checkpoints (not the same as raw SAVi encoder-only)

## Important note for this repo

The bundled SAVi checkpoints use a **different architecture / tensor shapes** than our lightweight
`modules/slot_world_model/slot_backbone.SlotAttentionEncoder` (e.g. SlotFormer SAVi uses
`slot_dim=128`, `init_latents`, `kernel_dist_layer`, etc.).

So these files are **useful as pretrained references**, but **cannot be loaded blindly** into our
current encoder without an explicit adapter / architecture alignment step.
