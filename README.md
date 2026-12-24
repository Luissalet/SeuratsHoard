# Seurat's Hoard

A voxel studio: draw voxel models in a 3D editor, turn pictures and sprites into voxel models, and export them to MagicaVoxel, Blender/Godot/Unity, a 3D printer or back to sprites.

[Leer en español](README.es.md)

## What it is

Seurat's Hoard is a local app of the Hoard family (default port 5250). It has a voxel editor and a generation pipeline in which a language model designs and builds voxel models from reference pictures, sprites, sprite sheets or a plain description, while Seurat runs the geometry, colouring, rendering and comparison itself.

## What it does

**Editor** (browser or Hoard window)
- The app interface is in Spanish, or in English when the browser is in another language (`static/english.js` holds the English of each sentence), and the 3D editor uses WebGL. Add, erase, paint, fill, pick colours and draw boxes, use X/Z symmetry or slice away upper layers. The editor supports undo/redo, palette editing, autosave and restorable versions. Create, duplicate, rename or trash models and drop images, `.vox` or `.schem` files into the app.

**Pictures to voxels**
- *Instant* (no model): *sprite 3D* (the sprite as a voxel diorama piece, picture on front and back with a rounded thickness), *inflate* (the front puffed up like a cushion), *extrude* (a slab) or *silhouette* (front and side views carved into a block, coloured from each view).
- *As an agent* (the default outside automatic character-by-parts generation): after a design brief, the language model runs its voxel program, sees the result or the error with the failing line, and can look at the model from any side. It can replace the program or edit fragments of it. With a sprite target it can revert to the best version. Each successful run is saved. Settings control the step and time budgets. Use `continue_from` to resume from a saved program and brief.
- *In fixed rounds* (`method: code`): the model uses the description and pictures to write a design brief and then a Python program (blended ellipsoids, tapered capsules, polygons, symmetry, NumPy masks). The pictures guide the design. Seurat runs the program in a separate process with a time limit and restricted imports and built-ins, shows the result and asks for a revised program in each round. The default grid size comes from `code_size` (64, configurable from 8 to 128).
- *As operations* (`method: ops`): the model uses the reference pictures and their pixel grids to sculpt the shape with operations such as ellipsoids, tapered capsules and polygon prisms. With automatic painting enabled, Seurat paints the front and back references onto the shape. Side painting is configurable. Use *Rondas de revisión* to choose how many additional rounds to allow. In each additional round, the model receives any operation errors, a front-silhouette comparison if there are references, and a six-view contact sheet if the grid contains voxels. Seurat restores the previous voxel grid if operations leave it empty, if `clear` is the only operation type, or if the grid started with at least 200 voxels and has less than 25% of them left. Reference roles include `front`, `side`, `top`, `back` and `extra`, plus `sheet` for sheets or animations and `view` for an additional sprite camera.
- *From a description alone*: generate an object, character or scene from a text prompt and choose the grid size. The selected method determines how Seurat builds and reviews it.
- *Characters by parts* (`method: parts`): in automatic mode, a new generation with the language model selects this method when there is a side sprite (including one found in a sprite sheet) and the target allows sprites; continuing a model already built by parts follows its own rule. The side sprite defines the profile. A plan assigns each part a type (`solid`, `fin`, `fan`, `pair`, `wings`, `decal`, `skip`) and can use shapes marked in the front and back sprites to set its width. Seurat checks the plan, brings disconnected wings or legs towards the body where possible, and paints from the front and back sprites when the silhouettes align. The model gets a view of the pixels assigned to each part and lit views of the result. A separate model call can review the first plan that builds. The *Partes del personaje* panel changes widths, wingspan, wing opening, leg spacing or part types and rebuilds the model. *Pedir el cambio* (or `continue_from` with a prompt) continues from the saved plan.
- *Game sprites as the target* (`target: sprite`, selected automatically for small pixel art): the agent method uses game sprites to size the default grid at about one voxel per pixel and judge the result. The side sprite is treated as a profile by default and counts double. The program can carve, fill and paint from it (`carve_side`, `extrude_side`, `paint_side`, `paint_view`). Each successful run shows the sprite and model from the same camera, with silhouette differences (red for missing, blue for extra) and match scores. The agent keeps its best-scoring version.
- *Sprite sheets and animated sprites*: Seurat reads up to 96 frames of a GIF, animated WebP or APNG and can split a sprite sheet into cells. It detects the grid from gaps or repeats, or you can give columns × rows. Use *Fotogramas* to review or change the guessed views. With the `sheet` role, each side gets its own camera and the other frames for that side count as poses.
- *Camera calibration*: with calibration enabled, sprite-target agent generation can refine the camera angles to match the model silhouette. *Calibrar con el modelo abierto* (`model_sprite_calibrate`) compares against the open model and can save the front/back and side pitch angles as settings.
- *Scenes by parts* (`method: scene`, grids up to 256 per side): the model plans the scene as boxes for the ground and objects, with sizes and placements, and the plan is shown as boxes before any object is built. Each distinct object is built once in its own grid by an agent loop. Seurat merges palettes and can settle objects onto what is below them. When review rounds are enabled and at least two objects were built, the model checks the layout once.
- *Rounds in 3D*: rounds with voxels are saved as snapshots. Use *Ver en 3D* to preview one in the editor, or *Guardar como modelo* to save it as a new model (`generate_round` with `save=true`).
- Seurat can read pixel art enlarged by an integer factor at its original size and make a flat background transparent. The reference picker accepts PNG, JPEG, GIF, WebP and BMP. Use the reference manager to rename or remove pictures.

**Lit renders and animation**
- The 3-D views of the review sheets (`look`, `model_look`: `lit`, `lit_front_left`, `lit_back_left`, `lit_back_right`, `lit_front`, `lit_top`, any yaw/pitch, `sheet_lit`) have real light: a key light with cast shadows, ambient occlusion in the creases and a ground that catches the shadow, computed without a GPU (setting `review_render`: lit or flat).
- Spin animations: a turntable of the model with that light, as GIF or WebM (VP9 through ffmpeg), from the Export tab or `model_spin`.

**Import and export**
- Export `.vox` (MagicaVoxel, round trip), `.glb` (vertex colours, greedy meshing), binary `.stl` in millimetres (closed mesh, z up, setting `voxel_mm`), a PNG of a supported view or an isometric sprite strip from four sides.
- In **Export**, use **PNG pose strip** for a quick sheet or **Pose sequence** to play up to 32 saved poses. Choose the cell size in voxels and the pixels per voxel. Each frame has a duration and an anchor measured from its lower left. **Update** checks the loop for changes in support. **Align** centres the lowest visible row of one pose on the baseline. Keep deliberate jumps as they are. Download the PNG sheet and the JSON with timings and positions. **Open JSON** renders the sequence again using the current saved models.
- Import `.vox` files and Minecraft `.schem` schematics (WorldEdit), or a 3D mesh (STL, OBJ, 3MF, GLB) with its colours, up to 192 voxels a side (`model_import_mesh`).

**The operation language.** Axes: x right, y up, z towards the viewer; `c` is a palette index and `c: 0` erases. Operations: `voxel`, `voxels`, `box`, `line` (with `r`/`r_to`: a tapered capsule), `prism` (a polygon with thickness: wings, fins, ears), `sphere`/`ellipsoid`, `cylinder`, `layer` (pixel rows on the front, side or top plane), `inflate`, `paint` (recolour the surface seen from a side), `lathe`, `recolor`, `mirror`, `move`, `clear`. Details in `seurat_hoard/voxels.py`.

## How to run it

Use Python 3.11 or later.

Windows:

```powershell
git clone https://github.com/Luissalet/SeuratsHoard.git
cd SeuratsHoard
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m seurat_hoard   # http://127.0.0.1:5250
```

Linux and macOS:

```sh
git clone https://github.com/Luissalet/SeuratsHoard.git
cd SeuratsHoard
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m seurat_hoard   # http://127.0.0.1:5250
```

Open the address printed by the launcher. The default port is 5250, so with the default host and port the address is http://127.0.0.1:5250. The Hoard Hub can also start the app. Models, references, renders, exports and settings are stored in `data/` by default.

- `--port` or `SEURAT_PORT` sets the preferred port. `PORT_STRICT=1` fails if another application is using that port. `--data-dir` or `SEURAT_DATA_DIR` changes the data folder.
- `--host` sets the listening address (default `127.0.0.1`). `SEURAT_ALLOWED_HOSTS` adds allowed request hosts. Use `--browser` to open the app on launch. `--no-browser` or `HOARD_NO_BROWSER=1` keeps the browser closed.

Settings cover reference size and colours, review rounds, reasoning effort and thinking tokens, automatic painting, camera calibration, lit or flat review views, scene limits, parallel jobs, a custom OpenAI-compatible model URL and name, and the STL and GLB scales. GIF spins work with the base dependencies. WebM spins need ffmpeg on the PATH or provided by `imageio-ffmpeg`.

## Connection with Faustus and the Hub

The read-only `seurat_link_health` tool returns the app ID and its HTTP status with an authenticated, argument-free call without consulting generation jobs or models.

**Family addresses.** The Hub palette and search can open models (`hoard://seurat/model/<id>`), exports (`export/<id>[/<format>]`), references (`reference/<id>`, with the `frames` locator), versions (`version/<id>/<version>`), generations (`generation/<id>`) and 3D rounds (`round/<id>/<round>`). Opening an address focuses and highlights the destination. If the item has gone, the studio offers a way back to the list.

Below the saved model's editor, **Related across the family** queries central memory in the personal sphere using the model's stored name. Generic names, unsaved previews and references are excluded from that query. The family handles `hoard://` links in read-only reports and results. The manifest's `x-knowledge` block declares that the studio publishes no records or events to central memory.

The plugin manifest is `faustus-plugin.json`. The Faustus icon opens the shared copilot panel when available (`HOARD_COPILOT=0` disables it). The stdio MCP bridge (`mcp_server.py`) connects to the local app. `SEURAT_URL` sets its address and `SEURAT_TOKEN_FILE` points it to the app’s credential file (`mcp-token` in the data folder by default). `SEURAT_TOKEN` can supply the credential directly. Set `SEURAT_BRIDGE_AUTOSTART=0` to disable automatic startup by a direct bridge.

HTTP integrations can check `GET /api/health`, discover tools and argument schemas with `GET /api/agent/tools`, and call them with `POST /api/agent/call` and the app’s Bearer credential. The app’s tools are grouped below.
- Models: `model_list`, `model_create`, `model_get` (set `voxels=true` for the voxel list), `model_duplicate`, `model_rename`, `model_resize`, `model_delete`, `model_ops`, `model_program` (with `sprites`), `model_palette`, `model_export`, `model_import_mesh`, `model_import_vox` (also imports `.schem`), `model_versions`, `model_restore`.
- Looking and comparing: `model_look` (returns a picture, also from the game overworld cameras and lit from any side), `model_sprite_match`, `model_sprite_calibrate`, `model_spin`.
- References: `reference_add`, `reference_list`, `reference_look`, `reference_grid`, `reference_frames`, `reference_delete`.
- Generation: `build_from_image`, `generate_start`, `generate_status`, `generate_list`, `generate_cancel`, `generate_round`, `sprite_parts_read`, `model_from_parts`, `model_parts_adjust`.
- Status and settings: `status`, `settings_get`, `settings_set`.

The direct HTTP routes include `POST /api/models/import` for `.vox` and `.schem` uploads, `GET /api/models/{model_id}/export/{fmt}` for exports, `GET /api/models/{model_id}/spin/{fmt}` for spins and `POST /api/models/{model_id}/calibrate` for camera calibration. Use `POST /api/build` for instant conversion, `POST /api/generate` and `GET /api/jobs/{job_id}` for generation, and `GET /api/references/{ref_id}/frames` for sprite frame details. The round routes `GET /api/jobs/{job_id}/rounds/{rnd}/model` and `POST /api/jobs/{job_id}/rounds/{rnd}/save` expose the preview and save actions.

**Changes by agents.** What an agent changes in a model can wait as a proposal under the editor. Each operation, piece of a program, colour or name is a change of its own: keep some, discard others, undo one. An operation may carry `label` and `reason`, the words the person reads.

**With the other apps.** A model goes out as GLB, STL, `.vox` or a picture, as a turning GIF or as a strip of its four sides. Pictures, 3D pieces and `.vox` files from other apps come in as models.

**Skills.** The `skills` block of `faustus-plugin.json` selects procedures from the family library, including building voxel models from sprites. When copies are available under `skills/` in the app’s data folder, they appear in the agent instructions and as MCP prompts. Use `skills_list` and `skill_read` to find and read them. The shared catalogue can also offer `skills_library`, `skills_assign` and `skills_refresh`. `HOARD_SKILLS=0` disables the skills shelf.

## Project layout

| Path | Contents |
|---|---|
| `seurat_hoard/` | the app: store, voxel engine and operation language, generation loops, parts, scenes, sprite cameras, sheets, lit renderer, exporters, API, static web interface |
| `seurat_hoard/hoard_link/` | vendored family library |
| `mcp_server.py` | MCP bridge |
| `faustus-plugin.json` | plugin manifest |
| `tests/` | test suite |
| `data/` | models, references, renders, settings (not tracked) |

## Tests

With the `dev` extra installed (`pip install -e ".[dev]"` in the virtual environment):

```
.venv\Scripts\python -m pytest
```

## Licence

MIT. Third-party components are listed in `THIRD_PARTY_NOTICES.md`.
