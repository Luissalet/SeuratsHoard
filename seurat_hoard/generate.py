"""Picture(s) to voxel model with the language model, in rounds.

1. Each reference is read into a small indexed grid (``images.index_picture``); its colours start the palette.
2. A starting model: ``inflate`` (the front puffed up), ``hull`` (front + side carved), ``extrude``, ``empty``, or the
   current content of a model (``into`` with ``start=current``: refine what is there).
3. The model gets the reference pictures as images, their grids as text, the palette, the starting model as a contact
   sheet, and the operation language; it answers JSON ``{"ops": [...], "palette_add": [...], "notes": "..."}``.
4. Review rounds: it sees the reference next to a contact sheet of the result (front, left, top, back, two isometric
   views), the front silhouette differences and any operation errors, and answers corrective operations (or
   ``{"done": true}``).

Every round is kept in the job log with its render, and the result is saved as a model (a new one, or a new version of
``into``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from . import builders
from .errors import SeuratError
from .hoard_link.ids import new_id
from . import scene as scenes
from . import spritecam
from .images import Indexed, index_picture, is_sprite_array, to_png
from .llm import ModelClient, parse_json
from .program import ProgramError, run_program
from .palette import DEFAULT_PALETTE, merge
from .render import ortho, png_bytes, render, sheet
from .rounds import save_snapshot
from .voxels import KEY_CHARS, MAX_SIDE, VoxelModel, apply_ops, norm_hex

log = logging.getLogger("seurat.generate")

ROLES = ("front", "side", "top", "back", "extra")
#: roles a reference entry may have: the picture roles, a sheet/animation to read all its sides from, a free view
ENTRY_ROLES = ROLES + ("sheet", "view")
STARTS = ("auto", "inflate", "hull", "extrude", "empty", "current")
METHODS = ("agent", "code", "ops", "scene")

OPS_GUIDE = """OPERATIONS (JSON objects, applied in order; c is a palette index, c:0 erases with the same shape):
SHAPE (use these to build volumes; most models need only these):
- {"op":"sphere","center":[x,y,z],"radii":[rx,ry,rz],"c":i}       ellipsoid (heads, bodies, bellies); "r":n for a ball;
  centres may be .5
- {"op":"line","from":[x,y,z],"to":[x,y,z],"r":r0,"r_to":r1,"c":i}  CAPSULE from one point to another, radius r0 at
  "from" tapering to r1 at "to": necks, tails, arms, legs, horns, feather tips. Without r: a one-voxel line.
- {"op":"prism","plane":"top","points":[[u,v],...],"from":a,"to":b,"c":i}   a POLYGON drawn on a plane and given
  thickness: WINGS, fins, ears, tail fans, blades, crests. plane front: u = x, v = y, thickness along z from a to b;
  plane side: u = z, v = y, thickness along x; plane top: u = x, v = z, thickness along y (a wing spread out sideways
  is a polygon on the top plane, 1-3 voxels thick, raised to its height with from/to = y).
- {"op":"cylinder","axis":"y","center":[x,z],"from":y0,"to":y1,"r":n,"c":i}   center = the two other coordinates
- {"op":"lathe","center":[x,z],"from":y0,"radii":[r0,r1,...],"c":i}   solid of revolution, one radius per y going up
- {"op":"box","from":[x,y,z],"to":[x,y,z],"c":i,"hollow":false}   inclusive corners
- {"op":"inflate","plane":"front","origin":[x0,y0],"center":zc,"depth":d,"profile":"round","rows":[...]}  pixel rows
  (front view) puffed into a cushion up to d voxels thick around z = zc (round | soft | flat).
- {"op":"mirror","axis":"x","keep":"low"}   copy the low-x half onto the high-x half (left-right symmetry)
- {"op":"move","by":[dx,dy,dz]}   {"op":"clear"}   {"op":"recolor","from_c":a,"to_c":b}
COLOUR AND DETAIL:
- {"op":"paint","side":"front","origin":[x0,y0],"rows":[...],"depth":1}  recolour the visible surface seen from a side
  (front|back|left|right|top|bottom) pixel by pixel; "." leaves a pixel alone. left: first column = back; right: first
  column = front; back: first column = the model's right side; top: first row = back.
- {"op":"layer","plane":"front","origin":[x0,y0],"from":z0,"to":z1,"rows":[...]}  pixel rows copied into a slab
  (plane side: columns = z, at x; plane top: rows = z, at y). Rows: the FIRST row is the TOP.
  Characters: "." = leave as it is, "0" = erase, 1-9 a-z A-Z = palette indices 1-61.
- {"op":"voxels","list":[[x,y,z,c],...]}   single voxels (eyes, claws; use sparingly)"""

SYSTEM = """You are a voxel sculptor working inside Seurat's Hoard, a voxel studio. You turn reference pictures (sprites,
pixel art, drawings, photos) into 3D voxel models that read clearly from every side, in the style of good voxel art:
solid rounded volumes, clean silhouettes, believable anatomy, flat colours, no stray voxels.

COORDINATES: the grid is size [X, Y, Z]. x grows to the right, y grows UP (y=0 is the floor), z grows TOWARDS the
viewer (z = Z-1 is the front surface). The FRONT view looks at the model from +z; the "left" view from -x; the top view
from +y. Every coordinate must stay inside 0..X-1, 0..Y-1, 0..Z-1. The creature faces +z (towards the viewer).

""" + OPS_GUIDE + """

HOW TO WORK (sculpt first, colour comes later):
- {paint_rule}
- Think like a sculptor in 3D, not in flat 2D layers. Plan the anatomy first: where the body sits in x, y and z, how
  long and thick it is, where the head is, how the neck joins, where each wing starts (shoulder), how far it spreads
  and in which direction, where the tail goes (usually backwards, towards z = 0), where the legs touch the floor.
  Write down that plan as coordinates in your thinking before answering.
- Build with parts: an ellipsoid for the body and the head, capsules (line with r) for necks, tails, legs and arms,
  prisms for wings, fins, ears and tail fans, then carve with c:0 where needed. Symmetric creatures: build the left
  half (low x) and mirror it. Use the palette colour of each part (body colour on the body, wing colour on the wings).
- Game and overworld sprites are NOT exact projections: they are drawn from above at an angle and squashed. Use them for
  the parts, their proportions and colours; do not copy them as flat slabs. A side picture tells you how deep the
  creature is and where the neck, wings and tail go along z.
- The model must look good from EVERY side: from the side a bird is a body with a neck forward and a tail backwards,
  wings spreading sideways (x) and maybe upwards, never a flat board. From the top it must have depth (z) too.
- Keep the answer compact: at most about 150 operations. Never list hundreds of single voxels.

ANSWER with ONE JSON object and nothing else:
{"notes":"one or two sentences on what you built","palette_add":["#rrggbb", ...],"ops":[ ... ]}
palette_add (optional) appends colours: the first new one gets the next free index."""

PAINT_AUTO = ("Seurat paints the front picture onto the front of your shape and the back picture onto its back "
              "automatically after every round, so your job is the SHAPE: the volume, the silhouette from every side and "
              "the colour of each part (the sides, top and underside keep your part colours, so choose them well and add "
              "darker shades there with paint where it helps).")
PAINT_TEXT = ("There are no reference pictures: build from the description. Give every part its own palette colour, "
              "with darker shades on the undersides and the back, and add small details (eyes, windows, patterns) with "
              "paint or single voxels. For a scene, lay out a ground first, then the objects on it, each from parts.")
PAINT_SELF = ("Colour comes after the shape: once the volume is right, use paint with the reference rows to put the face "
              "and the details on the curved surface, and darker shades on the back and the underside.")

REVIEW = """Review round {round} of {rounds}. The first picture(s) are the references (if any); the last picture is a
contact sheet of the CURRENT model (front, left, top, back flat views and two 3-D views (lit: cast shadows and ambient occlusion); labels on each tile).

Current model: size {size}, {count} voxels, bounds {bounds}.
{guard}{silhouette}
{errors}
{reference}
Look at every tile and ask: does it look like the creature from this side? Answer corrective operations applied ON TOP
of the current model (use c:0 to carve). Fix the biggest problems first: flat boards instead of volumes, missing or
wrong parts (neck, wings, tail, legs), wrong proportions, holes, floating pieces, the front silhouette. {paint_rule}
Never answer only {{"op":"clear"}}: if you rebuild, include the whole new model in the same answer.
If the model is already good, answer {{"done": true, "notes": "why", "ops": []}}.
Answer ONE JSON object: {{"notes": "...", "palette_add": [...], "ops": [...]}}"""


CODE_SYSTEM = """You are a voxel artist working inside Seurat's Hoard, a voxel studio. You build voxel models by writing a
short Python program that fills a voxel grid, the way the best voxel artists script their models: loops of feathers,
blended ellipsoids, tapered limbs, symmetry.

THE PROGRAM
PALETTE = ["#rrggbb", ...]   # up to 40 colours; index 1 is the FIRST colour; 0 is empty
def build(g):                # g: numpy uint8 array, shape (X, Y, Z), all zeros
    ...                      # g[x, y, z] = colour index (or masks: g[mask] = c)
Axes: x to the right, y UP (y = 0 is the ground), z TOWARDS the viewer. The subject faces +z (looks at the viewer).
Ready without import: np (numpy), math, X, Y, Z, and xs, ys, zs (float32 arrays of the grid's shape (X, Y, Z) with each
voxel's coordinates, for masks such as g[((xs-cx)/rx)**2 + ((ys-cy)/ry)**2 + ((zs-cz)/rz)**2 <= 1] = c); gx, gz (2D
ground coordinates, shape (X, Z)) for height maps. SHAPES: 3D masks are (X, Y, Z); a 2D ground map H is (X, Z) and must
be compared as H[:, None, :] (e.g. g[ys <= H[:, None, :]] = c), or use column_fill. Helpers:
  column_fill(g, c, height, base=None)    fill every ground column up to height[x, z] (terrain, hills, water)
  ellipsoid(g, c, center, radii)          sphere(g, c, center, r)
  capsule(g, c, a, b, r0, r1=None)        tube from point a to point b, radius r0 tapering to r1: necks, tails, legs,
                                          horns, single feathers, spikes, fingers
  box(g, c, lo, hi)                       inclusive corners
  polygon(g, c, points, plane, lo, hi)    flat polygon with thickness: plane "top" (points [x, z], thickness along y
                                          from lo to hi), "front" (points [x, y], along z) or "side" (points [z, y],
                                          along x): wing membranes, fins, tail fans, crests, blades
  mirror_x(g)                             copy the low-x half onto the high-x half (build the left side, then mirror)
  shade_by_height(g, c, c_dark, below_y)  recolour c to c_dark below a height (undersides)
c = 0 erases with the same shape. You may import math, numpy, random, itertools, functools and colorsys, nothing else (no
files, no os/sys, no double-underscore names). It must finish within a minute: use numpy masks, never a Python loop over
every voxel; loops over parts (feathers, segments, spikes, rings) are fine.

WHAT MAKES IT GOOD
- Use the grid: the subject spans most of X and Y (1-2 voxels of margin) and has real depth in Z.
- Solid, rounded, readable volumes: bodies and heads from overlapping ellipsoids, necks, limbs and tails from tapered
  capsules, wings from rows of overlapping tapered feathers fanning out (a loop of capsules or polygons), crests and tail
  fans the same way. Think in 3D: every part has a place in x, y AND z; the model must read from the side and from above,
  not only from the front. No paper-thin parts except wing membranes and fins (at least 2 voxels thick even there).
- Colours: 8-20 flat colours. Each main colour with a lighter shade (top, front-facing) and a darker one (underside,
  back, inner sides); accents for eyes, beak, markings. NO black outlines: they are a 2D sprite habit; voxels get their
  edges from the light.
- Understand the subject, do not trace pictures. Work from the written description, the DESIGN BRIEF and what you know
  about the subject (a known character, animal, building or object: recall its real anatomy, proportions, colours and
  characteristic details). Pictures, when there are any, are loose hints for colours and markings; never copy them
  pixel by pixel or as projections (game sprites are tiny, drawn from above at an angle and squashed). EXCEPTION: when a
  picture is itself a voxel build (blocks you can see), it is the STYLE AND QUALITY TARGET: reproduce how it is built
  (pose, proportions, scale, stepped rows of feathers or scales, colour bands, how parts overlap) at your grid's scale.
- Large organic parts are built like voxel artists do: wings as overlapping rows of feather blocks stepped like stairs,
  each row a colour band (base colour, then a light band, then the tips); tails as fans of long tapered feathers; necks
  as smooth S-curves of tapered capsules; heads with clear eyes (white with a dark pupil), beak and crest.
- A clear pose that fits the grid (for a flying creature: wings spread wide, slightly raised).

ANSWER: ONE JSON object {"notes": "what you built, in one or two sentences", "code": "<the complete program>"}"""

BRIEF_SYSTEM = """You are a voxel art director. Before anything is built you write the DESIGN BRIEF a voxel artist will
follow: you understand the subject and think it through in 3D. Use what you know about the subject (a known character,
creature, building or object: its real anatomy, proportions, colours and the details that make it recognisable) and the
user's description. Pictures, if any, are loose hints for colours and markings: do not describe or copy their pixels.

The brief must say, concretely, for a voxel grid of the given size (x right, y up, z towards the viewer; the subject
faces +z):
1. What the subject is and the 3-5 features that make it instantly recognisable.
2. The pose and how it fills the grid (bounding box in voxels).
3. Every part (body, head, neck, wings, tail, legs, crest, markings...; for a scene, every building and element) with
   its shape (ellipsoid, tapered tube, fan of feathers, polygon...), its size in voxels and its position in x, y AND z,
   and how it joins the others.
4. The palette: each colour as #rrggbb with what it is used for, including lighter and darker shades.
5. What must read from the side and from above (depth, overlaps), and the common mistakes to avoid for this subject.

ANSWER: ONE JSON object {"brief": "<the brief, plain text, as long as it needs>"}"""

AGENT_SYSTEM = CODE_SYSTEM.split("ANSWER: ONE JSON object")[0] + """YOU WORK IN A LOOP, LIKE A CAREFUL ARTIST AT THE MACHINE. Each answer is ONE JSON object with one action:
- {"action": "run", "notes": "what this version changes", "code": "<the COMPLETE program>"}: Seurat runs it and answers
  with the result (voxel count, colours) and a contact sheet, or with the error and the failing line.
- {"action": "look", "view": "iso" | "iso_front_left" | "iso_back_left" | "iso_back_right" | "front" | "back" | "left" |
  "right" | "top", "notes": "what you want to check"}: a large picture of the current model from that side.
- {"action": "edit", "notes": "what this changes", "edits": [{"old": "<exact text of the current program>", "new":
  "<its replacement>"}, ...]}: change only those parts of the program of the last version that ran and run it (each
  "old" must appear exactly once). Best for refining: change one or two parts at a time and keep what works.
- {"action": "revert", "notes": "why"}: go back to your best version so far (its model and program) when the last
  changes made things worse.
- {"action": "done", "notes": "why it is finished"}: when the model is excellent.
Run early (a first complete version), then look at it critically from several sides, fix what is wrong and refine the
details with edits, run again, and so on. Errors are normal: read the failing line and fix it. A run is the whole
program; an edit changes parts of it."""

SPRITE_TARGET = """
SPRITE TARGET (this overrides what is said above about pictures). The pictures marked FRONT, BACK and SIDE are the
subject's small pixel-art game sprites, and THEY ARE THE TARGET: build the 3D voxel version of exactly that sprite
design, the way voxel mods rebuild handheld-game overworld sprites in 3D: chunky, one voxel per sprite pixel, the
sprite's own flat colours, its proportions, its pose and its markings; not a realistic or different design. Other
pictures (official artwork) are only there so you understand the anatomy in 3D.

THE CAMERAS. The sprites were drawn from different angles:
- The SIDE sprite is a TRUE PROFILE with no camera angle ({side} degrees). It is the MOST IMPORTANT and most reliable
  view and it counts double in the score: it gives the exact length (z) and height (y) of every part. In your grid its
  column is z and its row is y, one pixel per voxel (the placement is given below and in SIDE). Match it first and
  exactly.
- The FRONT sprite shows the subject facing the camera from about {fb} degrees above the horizon, the BACK sprite from
  behind at the same height. Their HORIZONTAL axis is exactly x, one pixel per voxel: the sprite's width at each row is
  the width of the model there (wingspan, body, head). Their vertical axis mixes height and depth: lower in the picture
  can be NEARER the camera (seen from behind and above, a bird's tail fan lands at the bottom because it is the nearest
  part; wings spread flat show their whole top surface). Use them for x widths, for what is on top and on the back,
  and for colours of the upper surfaces, after the profile is right.

SPRITE TOOLS in the program (ready, no import):
  SPRITE_PALETTE                 the sprites' colours; start your palette with them: PALETTE = SPRITE_PALETTE + [extra
                                 shades], so index i+1 is SPRITE_PALETTE[i] (the tools paint with these indices)
  SIDE                           int array (Z, Y): the side sprite in grid coordinates, colour index per (z, y), 0 empty
  SIDE_MASK                      bool array (Z, Y): the side silhouette (outline included)
  extrude_side(g, x0, x1, c=None)  fill x0..x1 wherever the side sprite has a pixel (sprite colours, or colour c)
  carve_side(g)                  erase every voxel outside the side silhouette: run it after building the volumes and
                                 the profile is exact
  paint_side(g, depth=1)         colour the flanks seen from the side with the side sprite's colours
  paint_view(g, role, depth=1.5) colour the surface the front/back/side camera sees with that sprite's colours
A good way to work: build each part as a rounded volume of the right x width (from the front/back sprites) and the
right z/y extent (from SIDE), carve_side(g) so the profile is exact, then paint_view(g, "back") and paint_view(g,
"front") for the top and front colours and paint_side(g) last for the flanks, then mirror_x if you built one half
(mirror before painting if the colours are symmetric). Leave the black outline out (the tools already treat it as an
edge). Use extra lighter/darker shades only where the sprite has them.

After every run Seurat shows each sprite next to your model seen from the SAME camera at the sprite's resolution, and a
silhouette diff (red: in the sprite but missing in your model; blue: your model has it but the sprite does not), with
match scores. Drive them up: side 0.95 or better, front and back 0.85 or better, colours in the right places. The
contact sheet after it shows the model from the usual flat and 3-D views, to check it in 3D."""

SPRITE_BRIEF = """
THE PICTURES ARE THE TARGET: they are game sprites of the subject. The SIDE sprite is a true profile (no camera angle):
its columns are z and its rows y, one pixel per voxel, so it fixes the length and height of every part exactly and it
matters most. The FRONT and BACK sprites are drawn from about {fb} degrees above: their horizontal axis is exactly x (one
pixel per voxel: they give the widths), their vertical axis mixes height and depth (lower can mean nearer). The brief
must describe the 3D model that, seen from those cameras, looks like those sprites: the sprite's design, proportions,
pose and colours, one voxel per sprite pixel. Use the pixel maps given (coordinates) to place every part in x, y and z.
Other pictures (artwork) only help to understand the anatomy. Ignore the black outline."""

SCENE_PLAN = """You are a voxel scene planner working inside Seurat's Hoard, a voxel studio. A big scene is built BY PARTS:
you split it into objects, each object is then built by its own voxel program in its own small grid (at most 128 voxels
a side), and Seurat places the finished objects into the scene grid. Plan it like a level designer.

COORDINATES: the scene grid is [X, Y, Z]; x grows to the right, y grows UP (y = 0 is the floor), z grows TOWARDS the
viewer. An object's position is the corner of its own grid with the lowest x, y and z, in scene voxels. Its rotation turns
it around the vertical in quarter turns: 0 = its front faces +z (the viewer), 90 = +x, 180 = -z, 270 = -x; turned 90 or 270
its x and z sizes swap in the scene.

RULES
- If the scene stands on terrain, a pavement or a floor, make ONE object with "ground": true: size [X, h, Z] with h at
  most 12, position [0, 0, 0]. It is built first; every other object is SET DOWN on whatever is under it, so give them
  y = 0 (or the height of the thing they stand on, for something on a table).
- Every other object: its own size, as small as it can be while keeping its detail (each side 6 to 128), in scale with the
  others (choose one scale for the whole scene, e.g. 1 voxel = 10 cm, and keep to it), and one or more placements.
  Repeated objects (two benches, a row of trees) are ONE object with several placements, turned as needed.
- Keep every object inside the scene, apart from the others unless they touch on purpose, and laid out so the scene reads
  well from the front-right at about 30 degrees above.
- Describe each object for its builder: what it is, its parts and their proportions, colours, style, which side is its
  front.
- At most {max} objects.

ANSWER: ONE JSON object and nothing else:
{"notes": "the layout and the scale in one or two sentences", "objects": [{"name": "...", "description": "...",
"ground": false, "size": [x, y, z], "placements": [{"position": [x, y, z], "rotation": 0}]}]}"""

SCENE_REVIEW = """You planned this scene and every object is now built and placed: "{prompt}", scene grid {size}.
The FIRST picture is the scene lit, from the front-right; the SECOND is the scene from the top (the back of the scene at the
top of the picture, x to the right).
Placements now (objects other than the ground were set down on what is under them):
{listing}
Check the layout as a level designer: objects overlapping by mistake, floating, outside the scene, crowded or badly spaced,
facing the wrong way, out of scale with each other. Answer ONE JSON object with only the placements to change:
{{"notes": "...", "placements": [{{"name": "...", "index": 0, "position": [x, y, z], "rotation": 0}}]}}
or {{"done": true, "notes": "why it is good"}} if the layout is right."""

CODE_REVIEW = """Round {round} of {rounds}. Your previous program (below) built the model in the LAST picture: a contact
sheet with flat views (front, left, top, back) and two 3-D views (lit: cast shadows and ambient occlusion). The other pictures are the references.
Current model: grid {size}, {count} voxels, bounds {bounds}.
{problem}
Judge it as the subject itself, against the DESIGN BRIEF and the description (not by matching pictures pixel by pixel):
would someone recognise it at once from every side? Fix the biggest problems first: wrong anatomy or proportions, parts
of the brief missing or misplaced in depth (look at the left and top views), flat boards, holes, floating pieces, wrong
colours, missing characteristic details, a weak pose. Keep what already works. Answer the COMPLETE new program (it replaces the old one).
If the model is already excellent, answer {{"done": true, "notes": "why", "code": ""}}.
Answer ONE JSON object: {{"notes": "...", "code": "..."}}

Previous program:
```python
{code}
```"""


@dataclass
class Job:
    id: str
    params: dict[str, Any]
    status: str = "queued"                  # queued | running | done | failed | cancelled
    step: str = ""
    log: list[dict[str, Any]] = field(default_factory=list)
    rounds: list[dict[str, Any]] = field(default_factory=list)    # {round, notes, applied, errors, count, render}
    answers: list[str] = field(default_factory=list)              # raw model answers (renders dir, .txt)
    model_id: str = ""
    model_name: str = ""
    llm: str = ""
    error: str = ""
    warning: str = ""                       # the model failed part-way; what was built before is saved
    brief: str = ""                         # code method: the design brief written before the program
    sprites: list = field(default_factory=list)   # sprite target: spritecam.SpriteRef of the front/back/side sprites
    match: float = 0.0                      # sprite target: best mean silhouette match so far
    cameras: list = field(default_factory=list)   # sprite target: the cameras calibration found (one per sprite)
    parts: list = field(default_factory=list)     # scene: the planned objects and where they went
    created: float = field(default_factory=time.time)
    finished: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)

    def say(self, text: str) -> None:
        self.step = text
        self.log.append({"t": time.time(), "text": text})
        log.info("job %s: %s", self.id, text)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "step": self.step, "log": self.log[-80:], "rounds": self.rounds,
                "model_id": self.model_id, "model_name": self.model_name, "llm": self.llm, "error": self.error, "warning": self.warning, "brief": self.brief, "answers": self.answers,
                "target": "sprite" if self.sprites else ("free" if self.status != "queued" else self.params.get("target") or "auto"), "match": round(self.match, 3),
                "cameras": self.cameras, "parts": self.parts,
                "sprites": [{"role": s.role, "name": s.name, "poses": len(s.poses), "yaw": s.yaw, "pitch": s.pitch} for s in self.sprites],
                "created": self.created, "finished": self.finished,
                "params": {k: v for k, v in self.params.items() if k != "images"}}


class Generator:
    def __init__(self, services: Any):
        self.svc = services
        self.jobs: dict[str, Job] = {}
        self._queue: list[str] = []
        self._cv = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._stop = False

    # ------------------------------------------------------------------ queue
    def start(self) -> None:
        """Generations run side by side (``parallel_jobs`` workers): the model server answers several at once, and a
        round with long thinking takes many minutes."""
        if not self._threads:
            n = int(self.svc.settings["parallel_jobs"]) if hasattr(self.svc, "settings") else 2
            for i in range(max(1, n)):
                t = threading.Thread(target=self._worker, name=f"seurat-generate-{i + 1}", daemon=True)
                t.start()
                self._threads.append(t)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            for job in self.jobs.values():
                if job.status in ("queued", "running"):
                    self._cancel(job)
            self._queue.clear()
            self._cv.notify_all()

    def submit(self, params: dict[str, Any]) -> Job:
        refs = params.get("references") or []
        if not refs:
            if not str(params.get("prompt") or "").strip():
                raise SeuratError("invalid", "Give a reference picture or describe what to build.",
                                  "Upload a PNG first (reference_add) and pass its id, or write a prompt.")
            if params.get("use_model") is False:
                raise SeuratError("invalid", "Without pictures only the language model can build: use_model must be true.")
            if (params.get("start") or "auto") not in ("auto", "empty", "current"):
                raise SeuratError("invalid", "Without pictures start can only be auto, empty or current.")
        for r in refs:
            self.svc.store.reference(r["id"])
        if params.get("into"):
            self.svc.store.get(params["into"])
        if params.get("start") == "current" and not params.get("into"):
            raise SeuratError("invalid", "start=current needs into (the model to refine).")
        job = Job(id=new_id("g"), params=params)
        with self._cv:
            if self._stop:
                raise SeuratError("unavailable", "The generation service is stopping.")
            job.say("en cola")
            self.jobs[job.id] = job
            self._queue.append(job.id)
            self._prune()
            self._cv.notify_all()
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if not job:
            raise SeuratError("not_found", f"No generation job {job_id!r}.")
        return job

    def cancel(self, job_id: str) -> Job:
        with self._cv:
            job = self.get(job_id)
            self._cancel(job)
            return job

    @staticmethod
    def _cancel(job: Job) -> None:
        job.cancel.set()
        if job.status == "queued":
            job.status, job.finished = "cancelled", time.time()
            job.say("cancelado")

    def list(self) -> list[dict[str, Any]]:
        with self._cv:
            jobs = sorted(self.jobs.values(), key=lambda j: -j.created)
        return [j.to_dict() for j in jobs]

    def busy(self) -> bool:
        with self._cv:
            return any(j.status in ("queued", "running") for j in self.jobs.values())

    def _prune(self, keep: int = 30) -> None:
        done = sorted((j for j in self.jobs.values() if j.status not in ("queued", "running")), key=lambda j: j.created)
        for j in done[:-keep]:
            self.jobs.pop(j.id, None)

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job_id = self._queue.pop(0)
                job = self.jobs.get(job_id)
                if not job or job.status == "cancelled":
                    continue
                job.status = "running"
            try:
                self.run(job)
                with self._cv:
                    job.status = "cancelled" if job.cancel.is_set() else "done"
            except SeuratError as exc:
                job.status, job.error = "failed", exc.message
                job.say("error: " + exc.message)
            except Exception as exc:  # noqa: BLE001
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
                job.say("error inesperado: " + job.error)
                log.error("generation %s failed:\n%s", job.id, traceback.format_exc())
            job.finished = time.time()

    # ------------------------------------------------------------------ one job
    def run(self, job: Job) -> VoxelModel:
        p = job.params
        from . import partsgen
        if partsgen.wants(self, job):
            # a character from its sprites, part by part: the model decides the structure, Seurat the geometry
            return partsgen.run(self, job)
        settings = self.svc.settings
        max_side = int(p.get("max_side") or settings["max_side"])
        colors = int(p.get("colors") or settings["colors"])
        rounds = max(0, int(p.get("rounds") if p.get("rounds") is not None else settings["review_rounds"]))
        use_model = p.get("use_model", True)
        job.say("leyendo las referencias")
        refs: dict[str, list[tuple[dict[str, Any], Indexed, bytes]]] = {}
        for r in p["references"]:
            if (r.get("role") or "front") not in ENTRY_ROLES:
                raise SeuratError("invalid", f"Unknown role {r.get('role')!r}; use {', '.join(ENTRY_ROLES)}.")
        # sheets and animations become one picture per side they show (the other frames of each side are poses)
        expanded = self.svc.expand_references(p["references"])
        for e in expanded:
            role = "extra" if e["role"] == "view" else e["role"]
            if role not in ROLES:
                continue
            ix = index_picture(e["png"], max_side=max_side, colors=colors)
            refs.setdefault(role, []).append((e["meta"], ix, to_png(e["png"], 1024)))
        frames_used = [e for e in expanded if e.get("frames")]
        if frames_used:
            job.say("fotogramas: " + "; ".join(f"{e['role']} = {e['name']}" + (f" + {len(e['poses'])} poses" if e["poses"] else "")
                                               for e in frames_used))
        if refs and "front" not in refs:
            first_role = next(iter(refs))
            refs["front"] = [refs[first_role].pop(0)]
            if not refs[first_role]:
                refs.pop(first_role)
        front = refs["front"][0][1] if refs else None
        side = refs.get("side", [(None, None, None)])[0][1]
        top = refs.get("top", [(None, None, None)])[0][1]
        target = p.get("target") or "auto"
        if target not in ("auto", "sprite", "free"):
            raise SeuratError("invalid", "target must be auto, sprite or free.")
        job.sprites = []
        if target != "free":
            for e in expanded:
                if e["role"] in ("front", "back", "side", "view") and (target == "sprite" or is_sprite_array(e["rgba"])):
                    job.sprites.append(spritecam.SpriteRef(e["role"], e["name"], e["rgba"],
                                                           yaw=None if e.get("yaw") is None else float(e["yaw"]),
                                                           pitch=None if e.get("pitch") is None else float(e["pitch"]),
                                                           poses=list(e["poses"])))

        # ---- palette: the reference colours, a darker shade of each, a few greys
        palette: list[str] = []
        for role in ROLES:
            for _, ix, _ in refs.get(role, []):
                palette, _ = merge(palette, ix.palette, limit=40)
        ref_colors = list(palette)
        method = p.get("method") or settings["method"]
        if method not in METHODS:
            raise SeuratError("invalid", f"method must be one of {', '.join(METHODS)}.")
        if method == "scene":
            if not use_model:
                raise SeuratError("invalid", "A scene by parts needs the language model (use_model true).")
            job.sprites = []
            return self._scene_job(job, p, refs)
        if p.get("start") == "current" or not use_model:
            method = "ops"
        shades = []
        for c in list(palette):
            r, g, b = (int(c[i: i + 2], 16) for i in (1, 3, 5))
            shades.append("#%02x%02x%02x" % (int(r * 0.68), int(g * 0.68), int(b * 0.72)))
        palette, _ = merge(palette, shades + ["#151317", "#3a3640", "#8a8590", "#e8e4ea"], limit=len(KEY_CHARS))
        if not refs:
            palette = list(DEFAULT_PALETTE[: len(KEY_CHARS)])

        # ---- starting model
        start = p.get("start") or "auto"
        fallback = ""
        if start not in STARTS:
            raise SeuratError("invalid", f"start must be one of {', '.join(STARTS)}.")
        depth = int(p.get("depth") or 0)
        if refs:
            name = (p.get("name") or "").strip() or (refs["front"][0][0].get("name") or "Modelo") + " (voxel)"
        else:
            name = (p.get("name") or "").strip() or str(p.get("prompt")).strip().split("\n")[0][:60]
        into = p.get("into") or ""
        cont = p.get("continue_from") or ""
        if cont:
            # carry on an agent generation: the model's program, brief and grid are the starting point
            if method != "agent" or not use_model:
                raise SeuratError("invalid", "continue_from needs method agent.")
            model = self.svc.store.get(cont)
            if not (model.source or {}).get("program"):
                raise SeuratError("invalid", f"Model {cont!r} has no voxel program to continue from.")
            name, start = model.name, "continue"
        elif start == "current":
            model = self.svc.store.get(into)
            model.palette, _ = merge(model.palette, palette, limit=255)
        else:
            if start == "auto":
                # The model sculpts from nothing: the instant builders make flat slabs from angled sprites.
                fallback = ("hull" if side is not None else "inflate") if front is not None else ""
                start = "empty" if use_model else fallback
            if method in ("code", "agent"):
                start = "empty"
            if start == "empty" and method in ("code", "agent"):
                side_n = int(settings["code_size"])
                auto = [side_n, side_n, side_n]
                if job.sprites and method == "agent":
                    # one voxel per sprite pixel, like the voxel mods: X from the front/back width, Y and Z from the profile
                    auto = spritecam.grid_size(job.sprites)
                size = [min(MAX_SIDE, max(8, int(v))) for v in (p.get("size") or auto)]
                model = VoxelModel.empty("tmp", name, size, palette)
            elif start == "empty" and front is None:
                size = [min(MAX_SIDE, max(4, int(v))) for v in (p.get("size") or settings["new_size"])]
                model = VoxelModel.empty("tmp", name, size, palette)
            elif start == "empty":
                d = depth or (side.width if side is not None else max(4, round(max(front.width, front.height) * 0.8)))
                h = max(front.height, side.height if side is not None else 0)
                model = VoxelModel.empty("tmp", name, [front.width, h, min(d, MAX_SIDE)], palette)
            else:
                model = builders.build(start, front, side=side, top=top, depth=depth, name=name, base_palette=palette)
            if depth and model.size[2] < depth:
                model.resize([model.size[0], model.size[1], depth])
        if method in ("code", "agent") and not into and not cont:
            # Each working program is saved as it comes, so a crash or a restart part-way loses nothing.
            model.id, model.name = self.svc.store.new_id(), name
        job.say(f"modelo inicial: {start}, {model.size[0]}x{model.size[1]}x{model.size[2]}, {model.count} voxels")
        self._record(job, 0, "inicio: " + start, {"applied": 0, "errors": []}, model)

        llm_name = ""
        if use_model and not job.cancel.is_set():
            try:
                if method == "agent":
                    llm_name = self._agent_loop(job, model, refs, p, ref_colors)
                elif method == "code":
                    llm_name = self._code_rounds(job, model, refs, rounds, p, ref_colors)
                else:
                    llm_name = self._model_rounds(job, model, refs, rounds, start, p)
            except SeuratError as exc:
                if job.cancel.is_set():
                    pass                      # cancelled mid-call: handled below
                elif model.count == 0 and fallback:
                    model = builders.build(fallback, front, side=side, top=top, depth=depth, name=name, base_palette=palette)
                    start = fallback
                    self._record(job, len(job.rounds), "sin modelo: " + fallback, {"applied": 0, "errors": []}, model)
                elif model.count == 0:
                    raise
                # Keep what there is (the starting model and any round that worked) instead of losing it.
                job.warning = exc.message
                job.say(f"el modelo falló ({exc.message[:200]}); se guarda lo que había hasta ahí"
                        + (f" (o, si no había nada, el modelo instantáneo «{fallback}»)" if fallback else ""))
        job.llm = llm_name
        if job.cancel.is_set():
            if model.count == 0 and start != "current":
                job.say("cancelado antes de construir nada: no se guarda ningún modelo")
                return model
            job.say("cancelado: se guarda lo que había")

        # ---- save
        program = (model.source or {}).get("program") if method in ("code", "agent") else None
        if into:
            target = self.svc.store.get(into)
            target.grid, target.palette = model.grid, model.palette
            target.source = {"kind": "generated", "mode": start, "references": [r["id"] for r in p["references"]],
                             "prompt": p.get("prompt") or "", "llm": llm_name, "rounds": len(job.rounds) - 1, "job": job.id,
                             "method": method, **({"program": program} if program else {}), **({"brief": job.brief} if job.brief else {})}
            saved = self.svc.store.save(target, version_note="before generation " + job.id)
        else:
            if not model.id or model.id == "tmp":
                model.id = self.svc.store.new_id()
            model.name = name
            model.source = {"kind": "generated", "mode": start, "references": [r["id"] for r in p["references"]],
                            "prompt": p.get("prompt") or "", "llm": llm_name, "rounds": len(job.rounds) - 1, "job": job.id,
                            "method": method, **({"program": program} if program else {}), **({"brief": job.brief} if job.brief else {})}
            saved = self.svc.store.save(model)
        job.model_id, job.model_name = saved.id, saved.name
        job.say(f"guardado: {saved.name} ({saved.count} voxels)")
        return saved

    def _save_answer(self, job: Job, rnd: int, text: str, suffix: str = "") -> None:
        name = f"{job.id}-r{rnd}{suffix}.txt"
        try:
            (self.svc.config.renders_dir / name).write_text(text or "", encoding="utf-8")
            job.answers.append(name)
        except OSError:
            pass

    def review_sheet(self, model: VoxelModel, target: int = 900):
        """The contact sheet the model reviews and the job shows: flat views plus two 3-D views, lit (cast shadows,
        ambient occlusion) unless the setting review_render is flat."""
        return sheet(model, target, lit=self.svc.settings["review_render"] == "lit")

    def _record(self, job: Job, rnd: int, notes: str, result: dict[str, Any], model: VoxelModel) -> None:
        name = f"{job.id}-r{rnd}.png"
        path = self.svc.config.renders_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        snap = ""
        if model.count:
            path.write_bytes(png_bytes(self.review_sheet(model, 900)))
            # the round's voxels, so it can be opened in the 3-D editor later (rounds.py)
            snap = save_snapshot(self.svc.config.renders_dir, job.id, rnd, model)
        matches = result.get("matches") or []
        sprite_name = ""
        if matches:
            sprite_name = f"{job.id}-r{rnd}-sprites.png"
            (self.svc.config.renders_dir / sprite_name).write_bytes(png_bytes(spritecam.sheet(matches)))
        job.rounds.append({"round": rnd, "notes": notes, "applied": result.get("applied", 0), "errors": result.get("errors", [])[:12],
                           "count": model.count, "size": model.size, "render": name if model.count else "",
                           **({"snapshot": snap} if snap else {}), **({"part": result["part"]} if result.get("part") else {}),
                           **({"sprite_render": sprite_name, "match": round(spritecam.mean_iou(matches), 3),
                               "views": [m.to_dict() for m in matches]} if matches else {})})

    # ------------------------------------------------------------------ the model's part
    def _model_rounds(self, job: Job, model: VoxelModel, refs: dict, rounds: int, start: str, p: dict[str, Any]) -> str:
        settings = self.svc.settings
        client: ModelClient = self.svc.llm
        effort = p.get("effort") or settings["effort"]
        max_tokens = int(settings["max_tokens"])
        thinking_tokens = int(settings["thinking_tokens"])
        timeout = float(settings["timeout_s"])
        auto_paint = bool(settings["auto_paint"] if p.get("auto_paint") is None else p["auto_paint"])
        paint_rule = (PAINT_AUTO if auto_paint else PAINT_SELF) if refs else PAINT_TEXT
        system = SYSTEM.replace("{paint_rule}", paint_rule)
        ref_images = [img for role in ROLES for _, _, img in refs.get(role, [])][:4]
        text = self._first_prompt(model, refs, start, p)
        images = list(ref_images)
        if model.count:
            images.append(png_bytes(self.review_sheet(model, 900)))
        llm_name = ""
        total = 1 + rounds
        guard = ""
        for rnd in range(1, total + 1):
            if job.cancel.is_set():
                break
            label = f"ronda {rnd} de {total}" + (": pidiendo al modelo" if rnd == 1 else ": revisión")
            job.say(label)

            def progress(n_text: int, n_reason: int, label=label) -> None:
                job.step = f"{label} · " + (f"pensando: {n_reason} tokens" if n_reason and not n_text else
                                            f"escribiendo: {n_text} tokens" + (f" (tras pensar {n_reason})" if n_reason else ""))

            def ask(prompt: str) -> Any:
                return client.chat(system, prompt, images, max_tokens=max_tokens, effort=effort, timeout=timeout,
                                   on_progress=progress, cancel=job.cancel, thinking_tokens=thinking_tokens)

            answer = ask(text)
            llm_name = answer.model or llm_name
            self._save_answer(job, rnd, answer.text)
            if answer.reasoning:
                self._save_answer(job, rnd, answer.reasoning, suffix="-think")
            if answer.followed_up:
                job.say(f"ronda {rnd}: el razonamiento terminó por {answer.first_finish or '?'} sin respuesta; se pide aparte")
            job.say(f"respuesta de {llm_name or 'el modelo'} en {answer.seconds:.0f} s, ~{len(answer.text) // 4} tokens"
                    + (f" tras pensar {answer.reasoning_tokens} tokens" if answer.reasoning_tokens else "")
                    + (f" en {answer.thinking_calls} llamadas" if answer.thinking_calls > 1 else "")
                    + (" (la respuesta se pidió aparte con su razonamiento)" if answer.followed_up else "")
                    + {"length": " (cortada por el límite de tokens)", "loop": " (cortada: se repetía)", "think_budget": "",
                       "timeout": " (cortada por tiempo)"}.get(answer.finish, ""))
            if answer.finish == "cancelled":
                break
            try:
                data = parse_json(answer.text)
            except ValueError:
                job.say("la respuesta no traía JSON; se le pide de nuevo")
                answer = ask(text + "\n\nYour previous answer was not valid JSON. Answer ONLY the JSON object, compact.")
                self._save_answer(job, rnd, answer.text, suffix="b")
                try:
                    data = parse_json(answer.text)
                except ValueError:
                    raise SeuratError("failed", "The model did not answer valid JSON twice.", "Try again, or with fewer colours / a smaller size.") from None
            if data.get("salvaged"):
                job.say(f"respuesta incompleta: se aprovechan las {len(data.get('ops') or [])} operaciones completas")
            added = []
            for c in (data.get("palette_add") or [])[:40]:
                try:
                    hexc = norm_hex(c)
                except SeuratError:
                    continue
                if hexc not in model.palette and len(model.palette) < 255:
                    model.palette.append(hexc)
                    added.append(hexc)
            ops = data.get("ops") or []
            if not isinstance(ops, list):
                ops = []
            before_grid, before_count = model.grid.copy(), model.count
            result = apply_ops(model, ops, atomic=False) if ops else {"applied": 0, "errors": [], "count": model.count}
            notes = str(data.get("notes") or "")[:400]
            guard = ""
            reason = self._destructive(ops, before_count, model.count)
            if reason:
                model.grid = before_grid
                guard = (f"YOUR LAST ANSWER WAS REJECTED AND UNDONE: {reason}. The model below is the one from before it. "
                         "Answer a complete set of operations.\n")
                job.say(f"ronda {rnd}: respuesta descartada ({reason}); se mantiene el modelo anterior")
                result = {**result, "errors": [f"rejected: {reason}"] + list(result.get("errors") or [])}
            else:
                job.say(f"ronda {rnd}: {result['applied']} operaciones aplicadas, {len(result['errors'])} con error, {model.count} voxels"
                        + (f"; {len(added)} colores nuevos" if added else ""))
                if auto_paint and model.count:
                    painted = self._auto_paint(model, refs)
                    if painted:
                        job.say(f"ronda {rnd}: referencias pintadas sobre la forma ({painted} voxels)")
            self._record(job, rnd, notes, result, model)
            if (data.get("done") and not reason) or rnd == total:
                if data.get("done"):
                    job.say("el modelo da el resultado por bueno")
                break
            if refs:
                reference = ("The FRONT reference rows (plane front, origin [0,0]; same palette indices):\n"
                             + "\n".join(self._map_rows(refs["front"][0][1], model.palette)))
            else:
                reference = "What the user asked for: " + str(p.get("prompt") or "").strip()
            text = REVIEW.format(round=rnd + 1, rounds=total, size=model.size, count=model.count, bounds=model.bounds(),
                                 guard=guard, silhouette=self._silhouette_report(model, refs) if refs else "", errors=self._errors_text(result),
                                 reference=reference, paint_rule=paint_rule)
            text += "\n\n" + OPS_GUIDE + "\n\nPalette (index: colour):\n" + self._palette_text(model)
            images = list(ref_images) + ([png_bytes(self.review_sheet(model, 900))] if model.count else [])
        return llm_name

    def _code_rounds(self, job: Job, model: VoxelModel, refs: dict, rounds: int, p: dict[str, Any], ref_colors: list[str]) -> str:
        """The model writes a program that builds the voxels; Seurat runs it, shows the result and asks for a better
        program, round after round. The last program that worked is the model (kept in its source)."""
        settings = self.svc.settings
        client: ModelClient = self.svc.llm
        effort = p.get("effort") or settings["effort"]
        max_tokens = int(settings["max_tokens"])
        thinking_tokens = int(settings["thinking_tokens"])
        timeout = float(settings["timeout_s"])
        ref_images = [img for role in ROLES for _, _, img in refs.get(role, [])][:4]
        sx, sy, sz = model.size
        lines = [f"Build a voxel model in a grid of size X={sx}, Y={sy}, Z={sz}."]
        if p.get("prompt"):
            lines.append("What the user wants: " + str(p["prompt"]).strip())
        for role in ROLES:
            for meta, ix, _ in refs.get(role, []):
                lines.append(f"Reference picture '{meta.get('name')}' ({role}, {meta.get('width')}x{meta.get('height')} px).")
        if ref_colors:
            lines.append("Colours seen in the pictures (hints only): " + ", ".join(ref_colors[:24]))
        if not refs:
            lines.append("There are no pictures: build it from the description.")
        brief, b_model, cancelled = self._write_brief(job, client, lines, ref_images, effort, max_tokens, thinking_tokens, timeout)
        if cancelled:
            return b_model
        if brief:
            lines.append("\nDESIGN BRIEF (follow it):\n" + brief)
        text = "\n".join(lines)
        images = list(ref_images)
        llm_name, good_code, total = b_model, "", 1 + rounds
        for rnd in range(1, total + 1):
            if job.cancel.is_set():
                break
            label = f"ronda {rnd} de {total}" + (": el modelo escribe el programa" if rnd == 1 else ": revisión")
            job.say(label)

            def progress(n_text: int, n_reason: int, label=label) -> None:
                job.step = f"{label} · " + (f"pensando: {n_reason} tokens" if n_reason and not n_text else
                                            f"escribiendo: {n_text} tokens" + (f" (tras pensar {n_reason})" if n_reason else ""))

            answer = client.chat(CODE_SYSTEM, text, images, max_tokens=max_tokens, effort=effort, timeout=timeout,
                                 on_progress=progress, cancel=job.cancel, thinking_tokens=thinking_tokens)
            llm_name = answer.model or llm_name
            self._save_answer(job, rnd, answer.text)
            if answer.reasoning:
                self._save_answer(job, rnd, answer.reasoning, suffix="-think")
            job.say(f"respuesta de {llm_name or 'el modelo'} en {answer.seconds:.0f} s"
                    + (f" tras pensar {answer.reasoning_tokens} tokens" if answer.reasoning_tokens else "")
                    + (f" en {answer.thinking_calls} llamadas" if answer.thinking_calls > 1 else "")
                    + (" (la respuesta se pidió aparte con su razonamiento)" if answer.followed_up else ""))
            if answer.finish == "cancelled":
                break
            problem, result = "", {"applied": 0, "errors": []}
            try:
                data = parse_json(answer.text)
            except ValueError:
                data = {}
            code = data.get("code") if isinstance(data.get("code"), str) else ""
            notes = str(data.get("notes") or "")[:600]
            if data.get("done") and good_code:
                job.say("el modelo da el resultado por bueno")
                break
            if not code.strip():
                problem = "YOUR LAST ANSWER HAD NO PROGRAM (the JSON needs a \"code\" string with the complete program)."
                result["errors"] = ["no program in the answer"]
            else:
                self._save_answer(job, rnd, code, suffix=".py")
                job.say(f"ronda {rnd}: ejecutando el programa ({len(code.splitlines())} líneas)")
                res, fail = None, None
                for attempt in range(3):          # a crash is usually one line: up to two quick fixes without thinking
                    try:
                        res = run_program(code, model.size, timeout=float(settings["program_timeout_s"]))
                        break
                    except ProgramError as exc:
                        fail = exc
                        job.say(f"ronda {rnd}: el programa falló ({exc.message[:160]})" + ("; se pide el arreglo" if attempt < 2 else ""))
                        if attempt == 2 or job.cancel.is_set():
                            break
                        fix_text = ("\n".join(lines) + f"\n\nThis program FAILED with {exc.message}\n{exc.trace}\n\nFix the error (and any "
                                    "similar mistake elsewhere) without changing what the program builds. Answer ONE JSON object "
                                    "{\"notes\": \"...\", \"code\": \"<the complete fixed program>\"}.\n\n```python\n" + code + "\n```")
                        fixed = client.chat(CODE_SYSTEM, fix_text, [], max_tokens=max_tokens, effort="off", timeout=timeout,
                                            on_progress=progress, cancel=job.cancel)
                        try:
                            new_code = parse_json(fixed.text).get("code")
                        except ValueError:
                            new_code = None
                        if not isinstance(new_code, str) or not new_code.strip():
                            break
                        code = new_code
                        self._save_answer(job, rnd, code, suffix=f"-fix{attempt + 1}.py")
                if res is None:
                    exc = fail
                    problem = f"YOUR LAST PROGRAM FAILED: {exc.message}\n{exc.trace}".strip()
                    result["errors"] = [exc.message[:300]]
                if res is not None:
                    if res.count == 0:
                        problem = "YOUR LAST PROGRAM LEFT THE GRID EMPTY (did build(g) write into g?)."
                        result["errors"] = ["empty grid"]
                        job.say(f"ronda {rnd}: el programa no puso ningún voxel")
                    else:
                        model.grid, model.palette = res.grid, res.palette
                        model.source = {**(model.source or {}), "program": code}
                        good_code = code
                        result["applied"] = 1
                        job.say(f"ronda {rnd}: {res.count} voxels, {len(res.palette)} colores")
                        if model.id and model.id != "tmp" and not p.get("into"):
                            model.source = {**model.source, "kind": "generated", "method": "code", "job": job.id,
                                            "brief": job.brief, "prompt": p.get("prompt") or "", "partial": True}
                            self.svc.store.save(model, version_note=f"generation {job.id} round {rnd}")
                            job.model_id, job.model_name = model.id, model.name
            self._record(job, rnd, notes, result, model)
            if rnd == total:
                break
            base = good_code or code
            if not base:
                text = "\n".join(lines) + "\n\n" + problem
                continue
            text = CODE_REVIEW.format(round=rnd + 1, rounds=total, size=model.size, count=model.count, bounds=model.bounds(),
                                      problem=(problem + ("\nThe program shown is your LAST ONE THAT WORKED; the model in the picture is its result." if problem and good_code else "")),
                                      code=(code if problem and code and not good_code else base))
            text = "\n".join(lines) + "\n\n" + text
            images = list(ref_images) + ([png_bytes(self.review_sheet(model, 900))] if model.count else [])
        return llm_name

    def _write_brief(self, job: Job, client: ModelClient, lines: list[str], ref_images: list[bytes], effort, max_tokens: int,
                     thinking_tokens: int, timeout: float, extra: str = "") -> tuple[str, str, bool]:
        """The design brief: the model understands the subject in writing before any code."""
        job.say("el modelo piensa el encargo y escribe el brief de diseño")

        def brief_progress(n_text: int, n_reason: int) -> None:
            job.step = "brief de diseño · " + (f"pensando: {n_reason} tokens" if n_reason and not n_text else f"escribiendo: {n_text} tokens")

        b_answer = client.chat(BRIEF_SYSTEM + extra, "\n".join(lines), list(ref_images), max_tokens=max_tokens, effort=effort,
                               timeout=timeout, on_progress=brief_progress, cancel=job.cancel, thinking_tokens=thinking_tokens)
        if b_answer.finish == "cancelled":
            return "", b_answer.model or "", True
        try:
            brief = str(parse_json(b_answer.text).get("brief") or "").strip()
        except ValueError:
            brief = b_answer.text.strip()
        brief = brief[:20000]
        self._save_answer(job, 0, brief, suffix="-brief")
        job.brief = brief
        job.say(f"brief listo ({len(brief.split())} palabras, {b_answer.seconds:.0f} s)")
        return brief, b_answer.model or "", False

    @staticmethod
    def _content(text: str, images: list[bytes]) -> list[dict[str, Any]]:
        import base64
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for img in images:
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(img).decode()}})
        return parts

    def _agent_loop(self, job: Job, model: VoxelModel, refs: dict, p: dict[str, Any], ref_colors: list[str]) -> str:
        """The model works in a loop with tools, like an agent harness: it runs its program, gets the result or the error,
        looks at the model from any side, fixes and refines, and says when it is finished (or the step and time budgets
        end). Each run that works is saved."""
        settings = self.svc.settings
        client: ModelClient = self.svc.llm
        effort = p.get("effort") or settings["effort"]
        max_tokens = int(settings["max_tokens"])
        thinking_tokens = int(settings["thinking_tokens"])
        step_thinking = int(settings["agent_step_thinking"])
        timeout = float(settings["timeout_s"])
        max_steps = int(p.get("steps") or settings["agent_steps"])
        deadline = time.time() + 60 * float(p.get("minutes") or settings["agent_minutes"])
        ref_images = [img for role in ROLES for _, _, img in refs.get(role, [])][:4]
        sprites = job.sprites
        fb_pitch = float(p.get("sprite_pitch") if p.get("sprite_pitch") is not None else settings["sprite_pitch"])
        side_pitch = float(p.get("sprite_side_pitch") if p.get("sprite_side_pitch") is not None else settings["sprite_side_pitch"])
        calibrate = bool(settings["sprite_calibrate"] if p.get("calibrate") is None else p["calibrate"])
        part = str(p.get("_part") or "")                  # scenes: the object this loop builds
        base = int(p.get("_round_base") or 0)             # scenes: rounds of earlier objects come first
        tag = f"{part}: " if part else ""
        system, brief_extra = AGENT_SYSTEM, ""
        if sprites:
            system = AGENT_SYSTEM + SPRITE_TARGET.format(fb=int(fb_pitch), side=int(side_pitch))
            brief_extra = SPRITE_BRIEF.format(fb=int(fb_pitch), side=int(side_pitch))
            # the sprites at a size the model can read, labelled, then any other picture
            others = [img for role in ROLES if role not in ("front", "back", "side") for _, _, img in refs.get(role, [])]
            ref_images = [png_bytes(spritecam.board(sprites, fb_pitch, side_pitch))] + others[:2]
        sx, sy, sz = model.size
        lines = [f"Build a voxel model in a grid of size X={sx}, Y={sy}, Z={sz}."]
        if p.get("prompt"):
            lines.append("What the user wants: " + str(p["prompt"]).strip())
        for role in ROLES:
            for meta, ix, _ in refs.get(role, []):
                lines.append(f"Reference picture '{meta.get('name')}' ({role}, {meta.get('width')}x{meta.get('height')} px).")
        sprite_data = spritecam.program_data(sprites, model.size, fb_pitch, side_pitch) if sprites else None
        if sprites:
            pal = sprite_data["palette"]
            keys = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            lines.append("SPRITE_PALETTE (letter in the pixel maps = colour): "
                         + ", ".join(f"{keys[i % len(keys)]}={c}" for i, c in enumerate(pal)))
            for sp in sorted(sprites, key=lambda s: {"side": 0, "front": 1, "back": 2}.get(s.role, 3)):
                h, w = sp.rgba.shape[:2]
                head = f"\n{sp.role.upper()} sprite '{sp.name}', {w}x{h} pixels ('.' empty, '#' outline, letters = colours)"
                if sp.role == "side" and sprite_data.get("side_place") and sprite_data["views"]["side"]["name"] == sp.name:
                    pl = sprite_data["side_place"]
                    head += (f". In your grid pixel (column c, row r) is the voxel column z = {pl['z0']} + c, y = "
                             f"{pl['y0'] + pl['h'] - 1} - r (that is the SIDE array). The subject faces +z (right in this map).")
                elif sp.role == "side":
                    head += ", the other side (the first side sprite is the SIDE array)."
                elif sp.role == "view":
                    head += (", the subject from another side (its camera is found from your model's silhouette after each run; "
                             "it is judged like the others).")
                else:
                    facing = "facing the camera" if sp.role == "front" else "from behind"
                    mirrored = "; seen from behind, so x grows to the LEFT" if sp.role == "back" else ""
                    head += (f", camera {int(fb_pitch)} degrees above, {facing}: column = x (one pixel per voxel{mirrored}; the "
                             "subject's centre column is the middle of the model), rows mix height and depth.")
                if sp.poses:
                    head += (f" It has {len(sp.poses)} more frames of the same side (steps of a walk or an animation, under it on "
                             "the sprite board): they show how the legs, arms and tail move; build the neutral standing pose that "
                             "sits between them, and they count in the score too.")
                lines.append(head + ":\n" + spritecam.char_map(sp, pal))
        elif ref_colors:
            lines.append("Colours seen in the pictures (hints only): " + ", ".join(ref_colors[:24]))
        if not refs:
            lines.append("There are no pictures: build it from the description.")
        cont = p.get("continue_from") or ""
        if cont and (model.source or {}).get("brief"):
            brief, llm_name, cancelled = str(model.source["brief"]), "", False
            job.brief = brief
            job.say("se continúa desde el programa y el brief del modelo")
        elif p.get("_brief"):
            brief, llm_name, cancelled = str(p["_brief"]), "", False      # a scene object: the plan is its brief
        else:
            brief, llm_name, cancelled = self._write_brief(job, client, lines, ref_images, effort, max_tokens, thinking_tokens,
                                                           timeout, extra=brief_extra)
        if cancelled:
            return llm_name
        if brief:
            lines.append("\nDESIGN BRIEF (follow it):\n" + brief)
        lines.append(f"\nYou have up to {max_steps} actions and about {int((deadline - time.time()) / 60)} minutes. Start by running a first complete program.")
        history: list[dict[str, Any]] = []
        user_text, user_images = "\n".join(lines), list(ref_images)
        last_code, runs = "", 0
        best: dict[str, Any] = {"score": -1.0, "step": 0, "code": "", "grid": None, "palette": None}
        if cont:
            last_code = str(model.source["program"])
            matches = spritecam.match(model, sprites, fb_pitch, side_pitch) if sprites else []
            score = spritecam.mean_iou(matches)
            if sprites:
                best.update(score=score, step=0, code=last_code, grid=model.grid.copy(), palette=list(model.palette))
                job.match = score
            user_text += ("\n\nYou are CONTINUING an earlier generation. Your best program so far is below; it built the "
                          "current model" + (f" (mean silhouette match {score:.2f}):\n" + "\n".join(m.summary() + "\n" + spritecam.where(m, sprite_data, model.size) for m in matches)
                                             if sprites else "") + "\nThe pictures show it" + (" (sprite comparison, then contact sheet)" if sprites else "")
                          + ". Improve it: fix the worst views first and change a few things at a time.\n```python\n" + last_code + "\n```")
            user_images = ([png_bytes(spritecam.sheet(matches))] if sprites else list(ref_images)) + [png_bytes(self.review_sheet(model, 1100))]
        for step in range(1, max_steps + 1):
            if job.cancel.is_set():
                break
            left = deadline - time.time()
            if left <= 0:
                job.say("se acabó el tiempo del agente")
                break
            if step == max_steps or left < 300:
                user_text += "\n\nThis is your LAST action: answer a final {\"action\": \"run\"} with your best complete program (or {\"action\": \"done\"} if the current model is already your best)."
            label = f"{tag}paso {step} de {max_steps}"

            def progress(n_text: int, n_reason: int, label=label) -> None:
                job.step = f"{label} · " + (f"pensando: {n_reason} tokens" if n_reason and not n_text else
                                            f"escribiendo: {n_text} tokens" + (f" (tras pensar {n_reason})" if n_reason else ""))

            job.say(label + ": el modelo decide")
            answer = client.chat(system, user_text, user_images, max_tokens=max_tokens, effort=effort, timeout=timeout,
                                 on_progress=progress, cancel=job.cancel, thinking_tokens=step_thinking, history=history)
            llm_name = answer.model or llm_name
            if answer.finish == "cancelled":
                break
            self._save_answer(job, base + step, answer.text, suffix="-agent")
            try:
                data = parse_json(answer.text)
            except ValueError:
                data = {}
            action = str(data.get("action") or ("run" if data.get("code") else "")).lower()
            notes = str(data.get("notes") or "")[:600]
            # what the model said goes into the conversation (without the thinking); old pictures are dropped
            history.append({"role": "user", "content": self._content(user_text, user_images)})
            history.append({"role": "assistant", "content": json.dumps({k: data.get(k) for k in ("action", "notes", "view", "edits") if data.get(k)}
                                                                       | ({"code": "<the program, shown in the next message>"} if data.get("code") else {}))})
            for msg in history[:-4]:
                if isinstance(msg.get("content"), list):
                    msg["content"] = [part for part in msg["content"] if part.get("type") == "text"]
            job.say(f"{label}: {action or 'respuesta sin acción'}" + (f" — {notes[:160]}" if notes else "")
                    + f" ({answer.seconds:.0f} s" + (f", pensó {answer.reasoning_tokens}" if answer.reasoning_tokens else "") + ")")
            if action == "done":
                if model.count:
                    job.say("el modelo da el resultado por terminado")
                    break
                user_text, user_images = "There is no model yet: run a complete program first.", []
                continue
            if action == "look":
                view = str(data.get("view") or "iso")
                view = view if view in ("iso", "iso_front_left", "iso_back_left", "iso_back_right", "front", "back", "left", "right", "top", "bottom",
                                        "overworld_front", "overworld_back", "overworld_left", "overworld_right", "lit", "lit_front_left",
                                        "lit_back_left", "lit_back_right", "lit_front", "lit_top") else "iso"
                if not model.count:
                    user_text, user_images = "There is no model yet: run a program first.", []
                    continue
                if settings["review_render"] == "lit" and view.startswith("iso"):
                    view = {"iso": "lit"}.get(view, view.replace("iso_", "lit_"))      # the 3-D views with real light
                img = png_bytes(render(model, view, size=None, background="dark"))
                user_text, user_images = (f"The LAST picture is the current model from {view}"
                                          + (" (the others are the references again)" if ref_images else "") + ". Next action?"), list(ref_images) + [img]
                continue
            if action == "revert":
                if best["grid"] is None:
                    user_text, user_images = ("There is no best version to go back to" + ("" if sprites else " (only with a sprite "
                                              "target)") + ". Next action?"), []
                    continue
                model.grid, model.palette = best["grid"].copy(), list(best["palette"])
                model.source = {**(model.source or {}), "program": best["code"]}
                last_code = best["code"]
                matches = spritecam.match(model, sprites, fb_pitch, side_pitch)
                job.say(f"{label}: vuelve a la mejor versión ({'la de partida' if best['step'] == 0 else 'paso ' + str(best['step'])}, "
                        f"{best['score']:.2f})")
                user_text = (f"Back to your best version (match {best['score']:.2f}); edits now apply to its program:\n```python\n"
                             f"{last_code}\n```\n" + "\n".join(m.summary() + "\n" + spritecam.where(m, sprite_data, model.size) for m in matches)
                             + "\nNext action?")
                user_images = [png_bytes(spritecam.sheet(matches)), png_bytes(self.review_sheet(model, 1100))]
                continue
            edited = False
            if action == "edit":
                edits = data.get("edits") if isinstance(data.get("edits"), list) else []
                code, problem = last_code, ""
                if not last_code:
                    problem = "there is no program yet: run a complete one first"
                elif not edits:
                    problem = "the edit had no edits"
                for i, e in enumerate(edits if not problem else []):
                    old = str((e or {}).get("old") or "") if isinstance(e, dict) else ""
                    new = str((e or {}).get("new") or "") if isinstance(e, dict) else ""
                    n = code.count(old) if old else 0
                    if n != 1:
                        problem = (f"edit {i + 1}: its old text appears {n} times in the program (it must appear exactly once; "
                                   "copy it exactly, with enough lines around it)")
                        break
                    code = code.replace(old, new)
                if problem:
                    user_text, user_images = f"The edit was NOT applied: {problem}. Nothing changed. Next action?", []
                    continue
                edited, action = True, "run"
            else:
                code = data.get("code") if isinstance(data.get("code"), str) else ""
            if action != "run" or not code.strip():
                user_text, user_images = ("Your answer had no valid action. Answer ONE JSON object with action run (and the complete "
                                          "code), edit (and edits), look (and a view), revert or done."), []
                continue
            runs += 1
            self._save_answer(job, base + step, code, suffix=".py")
            if not edited:
                history[-1]["content"] = json.dumps({"action": "run", "notes": notes, "code": code})
            try:
                res = run_program(code, model.size, timeout=float(settings["program_timeout_s"]), sprites=sprite_data)
            except ProgramError as exc:
                job.say(f"{label}: el programa falló ({exc.message[:160]})")
                self._record(job, base + step, tag + notes, {"applied": 0, "errors": [exc.message[:300]], "part": part}, model)
                user_text, user_images = (f"The program FAILED: {exc.message}\n{exc.trace}\nFix it and run again (the model shown "
                                          "before, if any, is unchanged" + ("; edits still apply to the program of the last version that ran"
                                                                           if edited else "") + ")."), []
                continue
            if res.count == 0:
                job.say(f"{label}: el programa no puso ningún voxel")
                user_text, user_images = "The program ran but left the grid EMPTY. Fix it.", []
                continue
            model.grid, model.palette = res.grid, res.palette
            model.source = {**(model.source or {}), "program": code}
            last_code = code
            job.say(f"{label}: {res.count} voxels, {len(res.palette)} colores")
            cam_text = ""
            if sprites and calibrate and (runs == 1 or runs % 3 == 0 or any(s.role == "view" and s.yaw is None for s in sprites)):
                # the cameras that drew the sprites, found from this model's silhouette (only within a narrow range while
                # the model is being built, and only when a sprite matches clearly better from there)
                cams = spritecam.calibrate(model, sprites, fb_pitch, side_pitch, search=spritecam.SEARCH_GENERATION)
                changes = spritecam.apply_cameras(sprites, cams, min_gain=0.02)
                if changes:
                    job.cameras = [{"role": s.role, "name": s.name, "yaw": s.yaw, "pitch": s.pitch} for s in sprites]
                    sprite_data = spritecam.program_data(sprites, model.size, fb_pitch, side_pitch)
                    job.say(f"{label}: cámara calibrada — " + "; ".join(changes))
                    cam_text = ("\nCAMERAS CALIBRATED from your model's silhouette (the scores, the sprite tools and paint_view now "
                                "use them): " + "; ".join(changes) + ".")
                    if best["grid"] is not None:                 # the best so far is judged again with the new cameras
                        old = model.copy()
                        old.grid, old.palette = best["grid"], list(best["palette"])
                        best["score"] = spritecam.mean_iou(spritecam.match(old, sprites, fb_pitch, side_pitch))
            matches = spritecam.match(model, sprites, fb_pitch, side_pitch) if sprites else []
            score = spritecam.mean_iou(matches)
            self._record(job, base + step, tag + notes, {"applied": 1, "errors": [], "matches": matches, "part": part}, model)
            if sprites:
                job.say(f"{label}: coincidencia con los sprites {score:.2f} (" + ", ".join(f"{m.role} {m.iou:.2f}" for m in matches) + ")")
            if model.id and model.id != "tmp" and not p.get("into"):
                model.source = {**model.source, "kind": "generated", "method": "agent", "job": job.id, "brief": job.brief,
                                "prompt": p.get("prompt") or "", "partial": True}
                self.svc.store.save(model, version_note=f"generation {job.id} step {step}" + (f" (sprite match {score:.2f})" if sprites else ""))
                job.model_id, job.model_name = model.id, model.name
            job.match = max(job.match, score)
            if sprites and score > best["score"] + 1e-6:
                best.update(score=score, step=step, code=code, grid=model.grid.copy(), palette=list(model.palette))
            user_text = (f"It ran: {res.count} voxels, {len(res.palette)} colours, bounds {model.bounds()}. The LAST picture is a contact "
                         "sheet of the model (front, left, top, back, two 3-D views (lit: cast shadows and ambient occlusion))"
                         + ("; the pictures before it are the references again" if ref_images else "") + ". Be a harsh critic: compare "
                         "it with the references and the brief part by part (proportions, silhouette, pose, colours, the features that make "
                         "it recognisable) and list what is wrong before deciding. Next action: run an improved complete program, look "
                         "closer from a side, or done only if it is truly excellent.")
            user_images = list(ref_images) + [png_bytes(self.review_sheet(model, 1100))]
            if sprites:
                user_text = (f"It ran: {res.count} voxels, {len(res.palette)} colours, bounds {model.bounds()}. Mean silhouette match "
                             f"{score:.2f}.\n" + "\n".join(m.summary() + "\n" + spritecam.where(m, sprite_data, model.size) for m in matches)
                             + "\nThe FIRST picture puts each sprite next to "
                             "your model seen from the same camera and the silhouette diff (red missing, blue extra); the SECOND is a "
                             "contact sheet of the model (front, left, top, back, two 3-D views (lit: cast shadows and ambient occlusion)). Be a harsh critic: go through "
                             "each view, find which part of your model makes each red and blue area (remember the camera looks down: "
                             "lower in the front/back picture can mean nearer), and how the colours differ, and list what is wrong "
                             "before deciding. Next action: run an improved complete program, look closer (views include "
                             "overworld_front, overworld_back, overworld_left, overworld_right), or done only if every view matches.")
                user_images = [png_bytes(spritecam.sheet(matches)), png_bytes(self.review_sheet(model, 1100))]
                if best["step"] != step and best["score"] > score + 0.01:
                    user_text += (f"\nThis run is WORSE than your best so far (step {best['step']}, match {best['score']:.2f}). Unless this "
                                  "change is on its way to something better, go back to that program (it is in this conversation) "
                                  "and change less at a time.")
                elif best["step"] == step:
                    user_text += "\nThis is your best version so far."
            user_text += cam_text
            if edited:
                user_text += "\nThe program after your edits (the next edits apply to it):\n```python\n" + code + "\n```"
        if not last_code and not model.count:
            raise SeuratError("failed", "The model never produced a working program.")
        if sprites and best["grid"] is not None and spritecam.mean_iou(spritecam.match(model, sprites, fb_pitch, side_pitch)) < best["score"] - 1e-6:
            # what is kept is the best version, not the last one
            model.grid, model.palette = best["grid"], best["palette"]
            model.source = {**(model.source or {}), "program": best["code"]}
            job.say(f"se queda la mejor versión: {'la de partida' if best['step'] == 0 else 'paso ' + str(best['step'])} "
                    f"(coincidencia {best['score']:.2f})")
            self._record(job, max((r["round"] for r in job.rounds), default=0) + 1, "mejor versión",
                         {"applied": 1, "errors": [], "matches": spritecam.match(model, sprites, fb_pitch, side_pitch)}, model)
        return llm_name

    # ------------------------------------------------------------------ scenes by parts
    def _scene_job(self, job: Job, p: dict[str, Any], refs: dict) -> VoxelModel:
        """A big scene in parts: the model plans it as objects (sizes, positions, turns; repeated objects placed several
        times), each object is built by its own agent loop in its own grid, Seurat places them (set down on what is under
        them) into one model, and the model checks the layout once from a lit view and the top."""
        settings = self.svc.settings
        client: ModelClient = self.svc.llm
        effort = p.get("effort") or settings["effort"]
        max_tokens, thinking_tokens = int(settings["max_tokens"]), int(settings["thinking_tokens"])
        timeout = float(settings["timeout_s"])
        size = [min(MAX_SIDE, max(16, int(v))) for v in (p.get("size") or settings["scene_size"])]
        X, Y, Z = size
        max_objects = int(settings["scene_objects"])
        steps = int(p.get("steps") or settings["scene_steps"])
        minutes = float(p.get("minutes") or settings["agent_minutes"])
        rounds = max(0, int(p.get("rounds") if p.get("rounds") is not None else 1))
        prompt = str(p.get("prompt") or "").strip()
        ref_images = [img for role in ROLES for _, _, img in refs.get(role, [])][:3]
        name = (p.get("name") or "").strip() or (prompt.split("\n")[0][:60] or "Escena")
        started = time.time()

        def progress(n_text: int, n_reason: int, label: str = "plan de la escena") -> None:
            job.step = f"{label} · " + (f"pensando: {n_reason} tokens" if n_reason and not n_text else f"escribiendo: {n_text} tokens")

        # ---- 1. the plan
        job.say(f"el modelo planifica la escena por objetos ({X}x{Y}x{Z})")
        text = (f"Plan this voxel scene: {prompt or 'a scene from the pictures'}\nScene grid: X={X}, Y={Y}, Z={Z} (each object's own "
                f"grid at most {scenes.MAX_PART} a side; the ground may span the whole scene).")
        if ref_images:
            text += "\nThe pictures attached are references for the scene (hints for the look, not to trace)."
        system = SCENE_PLAN.replace("{max}", str(max_objects))
        answer = client.chat(system, text, ref_images, max_tokens=max_tokens, effort=effort, timeout=timeout, on_progress=progress,
                             cancel=job.cancel, thinking_tokens=thinking_tokens)
        if answer.finish == "cancelled" or job.cancel.is_set():
            job.say("cancelado antes de construir nada: no se guarda ningún modelo")
            return VoxelModel.empty("tmp", name, size)
        llm_name = answer.model or ""
        self._save_answer(job, 0, answer.text, suffix="-plan")
        try:
            data = parse_json(answer.text)
        except ValueError:
            again = client.chat(system, text + "\n\nYour previous answer was not valid JSON. Answer ONLY the JSON object.", ref_images,
                                max_tokens=max_tokens, effort="off", timeout=timeout, cancel=job.cancel)
            try:
                data = parse_json(again.text)
            except ValueError:
                raise SeuratError("failed", "The model did not answer a valid scene plan.") from None
        parts = scenes.parse_plan(data, size, max_objects)
        notes = str(data.get("notes") or "").strip()
        job.brief = (notes + "\n\n" if notes else "") + "\n".join(
            f"- {pt.name}{' (suelo)' if pt.ground else ''}: {pt.size[0]}x{pt.size[1]}x{pt.size[2]}, "
            + ", ".join(f"en {pl.position} giro {pl.rotation}" for pl in pt.placements) + f". {pt.description}" for pt in parts)
        job.parts = [pt.to_dict(program=False) for pt in parts]
        job.say(f"plan: {len(parts)} objetos, {sum(len(pt.placements) for pt in parts)} colocaciones")
        boxes, box_pal = scenes.layout_boxes(size, parts)
        preview = VoxelModel.empty("tmp", name, size, box_pal)
        preview.grid = boxes
        self._record(job, 0, "plan: " + ", ".join(pt.name for pt in parts), {"applied": 0, "errors": []}, preview)

        # ---- 2. every object in its own grid, by its own agent loop
        nxt = 1
        comp: Optional[VoxelModel] = None
        for i, pt in enumerate(parts):
            if job.cancel.is_set():
                break
            left = minutes - (time.time() - started) / 60
            share = max(3.0, left / max(1, len(parts) - i))
            others = ", ".join(o.name for o in parts if o is not pt) or "nothing else"
            sx, sy, sz = pt.size
            ground_rule = (f"It is the GROUND of the whole scene: fill the whole X x Z footprint, keep it low (its top at most "
                           f"{min(sy, 12)} voxels high, mostly flat, paths and details painted into its top), because every other "
                           "object is set down on it." if pt.ground else
                           "Stand it on y = 0, centred in x and z, filling most of its grid; its front faces +z.")
            brief = (f"This is ONE OBJECT of a bigger voxel scene ({prompt}). The scene ({X}x{Y}x{Z}) also has: {others}. Build ONLY "
                     f"'{pt.name}': {pt.description}\nIts own grid is X={sx}, Y={sy}, Z={sz}. {ground_rule} Seurat places it in the "
                     "scene afterwards. Flat colours with lighter tops and darker undersides, solid volumes, clear details.")
            job.say(f"objeto {i + 1} de {len(parts)}: {pt.name} ({sx}x{sy}x{sz})")
            obj = VoxelModel.empty("tmp", pt.name, pt.size, DEFAULT_PALETTE)
            sub = {"prompt": f"{pt.name}: {pt.description}", "steps": steps, "minutes": share, "effort": p.get("effort"),
                   "_brief": brief, "_part": pt.name, "_round_base": nxt - 1}
            try:
                llm_name = self._agent_loop(job, obj, {}, sub, []) or llm_name
            except SeuratError as exc:
                if job.cancel.is_set():
                    break
                job.say(f"{pt.name}: falló ({exc.message[:160]}); la escena sigue sin él")
                job.warning = (job.warning + " " if job.warning else "") + f"{pt.name}: {exc.message[:120]}"
            if obj.count:
                pt.grid, pt.palette = obj.grid.copy(), list(obj.palette)
                pt.program = str((obj.source or {}).get("program") or "")
            nxt = max((r["round"] for r in job.rounds), default=0) + 1
            comp = self._compose_scene(job, name, size, parts, nxt, f"escena: {i + 1} de {len(parts)} objetos")
            nxt += 1
        built = [pt for pt in parts if pt.grid is not None]
        if not built:
            if job.cancel.is_set():
                job.say("cancelado antes de construir nada: no se guarda ningún modelo")
                return preview
            raise SeuratError("failed", "No object of the scene was built.")
        if comp is None:
            comp = self._compose_scene(job, name, size, parts, nxt, "escena")

        # ---- 3. the layout checked once from a lit view and the top
        if rounds and not job.cancel.is_set() and len(built) > 1:
            job.say("el modelo revisa la composición de la escena")
            listing = "\n".join(f"- {pt.name} index {k}: position {pl.position}, rotation {pl.rotation}, size {pt.size}"
                                + (" (ground)" if pt.ground else "") for pt in parts for k, pl in enumerate(pt.placements))
            from .lit import lit as lit_view
            imgs = [png_bytes(lit_view(comp, 45.0, 32.0, 900)), png_bytes(render(comp, "top", size=max(2, 640 // max(X, Z)), background="dark"))]
            review = SCENE_REVIEW.format(size=size, listing=listing, prompt=prompt)
            ans = client.chat(SCENE_PLAN.replace("{max}", str(max_objects)).split("ANSWER:")[0], review, imgs, max_tokens=max_tokens, effort=effort,
                              timeout=timeout, on_progress=lambda a, b: progress(a, b, "revisión de la escena"), cancel=job.cancel,
                              thinking_tokens=int(settings["agent_step_thinking"]))
            self._save_answer(job, nxt, ans.text, suffix="-layout")
            try:
                fix = parse_json(ans.text)
            except ValueError:
                fix = {}
            moved = 0
            for ch in (fix.get("placements") or []) if isinstance(fix, dict) else []:
                if not isinstance(ch, dict):
                    continue
                pt = next((q for q in parts if q.name == str(ch.get("name") or "")), None)
                k = int(ch.get("index") or 0)
                if pt is None or not 0 <= k < len(pt.placements):
                    continue
                pl = pt.placements[k]
                # what changes the scene: x, z and the turn (y too for what is not set down on the ground)
                where = lambda q: (q.position[0], q.position[2], q.rotation) + (() if q.settle else (q.position[1],))
                before = where(pl)
                try:
                    if ch.get("position") is not None:
                        pl.position = scenes._int3(ch["position"], "position")
                    if ch.get("rotation") is not None:
                        pl.rotation = int(round(float(ch["rotation"]) / 90.0)) * 90 % 360
                except SeuratError:
                    continue
                moved += where(pl) != before                                # only real changes count
            if moved:
                job.say(f"revisión: {moved} colocaciones cambiadas" + (f" — {str(fix.get('notes'))[:160]}" if fix.get("notes") else ""))
                comp = self._compose_scene(job, name, size, parts, nxt, "escena revisada: " + str(fix.get("notes") or "")[:200])
            else:
                job.say("revisión: la composición se queda como está" + (f" — {str(fix.get('notes'))[:160]}" if fix.get("notes") else ""))
        job.parts = [pt.to_dict(program=False) for pt in parts]
        job.llm = llm_name

        # ---- 4. save
        source = {"kind": "scene", "method": "scene", "prompt": prompt, "llm": llm_name, "job": job.id, "brief": job.brief,
                  "references": [r["id"] for r in p.get("references") or []], "parts": [pt.to_dict() for pt in parts]}
        into = p.get("into") or ""
        if into:
            target = self.svc.store.get(into)
            target.grid, target.palette = comp.grid, comp.palette
            target.source = source
            saved = self.svc.store.save(target, version_note="before generation " + job.id)
        else:
            comp.id, comp.name, comp.source = self.svc.store.new_id(), name, source
            saved = self.svc.store.save(comp)
        job.model_id, job.model_name = saved.id, saved.name
        job.say(f"guardado: {saved.name} ({saved.count} voxels, {len(built)} de {len(parts)} objetos)")
        return saved

    def _compose_scene(self, job: Job, name: str, size: list[int], parts: list, rnd: int, notes: str) -> VoxelModel:
        grid, pal, report = scenes.compose(size, parts)
        comp = VoxelModel.empty("tmp", name, size, pal or ["#ffffff"])
        comp.grid = grid
        problems = [f"{e['name']}: " + ("outside the scene" if e.get("outside") else f"{e['clipped']} voxels outside")
                    for e in report if e.get("outside") or e.get("clipped")]
        job.parts = [pt.to_dict(program=False) for pt in parts]
        for pd, pt in zip(job.parts, parts):
            pd["placed"] = [e for e in report if e["name"] == pt.name]
        self._record(job, rnd, notes, {"applied": 1, "errors": problems, "part": "escena"}, comp)
        return comp

    @staticmethod
    def _destructive(ops: list, before: int, after: int) -> str:
        """Why a round's answer should be undone ('' when it is fine): it emptied the model, only cleared it, or
        destroyed most of it."""
        kinds = [str(o.get("op")) for o in ops if isinstance(o, dict)]
        if after == 0 and (before > 0 or ops):
            return "it left the model empty"
        if kinds and all(k == "clear" for k in kinds):
            return "it only cleared the model"
        if before >= 200 and after < before * 0.25:
            return f"it destroyed most of the model ({before} -> {after} voxels)"
        return ""

    def _auto_paint(self, model: VoxelModel, refs: dict) -> int:
        """Paint the reference pictures onto the model's surface: side pictures on both sides, the back picture on
        the back, the front picture last on the front (it wins at the edges). Returns how many voxels changed."""
        sx, sy, sz = model.size
        before = model.grid.copy()
        ops: list[dict[str, Any]] = []
        # Side sprites are drawn from another angle and squashed: painted onto the sculpted side they scatter outline
        # pixels over wings and neck. Only with paint_sides on.
        for _, ix, _ in (refs.get("side", [])[:1] if self.svc.settings["paint_sides"] else []):
            rows = self._map_rows(ix, model.palette)
            z0 = max(0, (sz - ix.width) // 2)
            ops.append({"op": "paint", "side": "left", "origin": [z0, 0], "rows": rows})
            ops.append({"op": "paint", "side": "right", "origin": [max(0, sz - z0 - ix.width), 0], "rows": [r[::-1] for r in rows]})
        for _, ix, _ in refs.get("back", [])[:1]:
            ops.append({"op": "paint", "side": "back", "origin": [max(0, (sx - ix.width) // 2), 0], "rows": self._map_rows(ix, model.palette)})
        for _, ix, _ in refs.get("front", [])[:1]:
            ops.append({"op": "paint", "side": "front", "origin": [0, 0], "rows": self._map_rows(ix, model.palette)})
        apply_ops(model, ops, atomic=False)
        return int((model.grid != before).sum())

    @staticmethod
    def _palette_text(model: VoxelModel) -> str:
        return ", ".join(f"{i + 1}{'(' + KEY_CHARS[i] + ')' if i < len(KEY_CHARS) else ''}:{c}" for i, c in enumerate(model.palette))

    def _first_prompt(self, model: VoxelModel, refs: dict, start: str, p: dict[str, Any]) -> str:
        sx, sy, sz = model.size
        lines = [f"Build a voxel model in a grid of size [{sx}, {sy}, {sz}] (x, y, z)."]
        if p.get("prompt"):
            lines.append("What the user wants: " + str(p["prompt"]).strip())
        lines.append("Palette (index(character): colour): " + self._palette_text(model))
        if refs:
            lines.append("Grid characters in the reference rows use the SAME indices as the palette.")
        for role in ROLES:
            for meta, ix, _ in refs.get(role, []):
                # the reference's own colours mapped to model palette indices
                mapped = self._map_rows(ix, model.palette)
                where = {"front": "plane front, origin [0,0] (fills x 0..%d, y 0..%d)" % (ix.width - 1, ix.height - 1),
                         "side": "the model seen from its left side (first column = back z=0, last column = front; the creature faces right)",
                         "top": "plane top (first row = back)", "back": "the model seen from behind (columns are mirrored)",
                         "extra": "extra view for context"}[role]
                lines.append(f"\nReference '{meta.get('name')}' as the {role.upper()} view, {ix.width}x{ix.height} pixels, {where}:")
                lines += mapped
        if model.count:
            lines.append(f"\nThe grid already holds a STARTING MODEL ({start}: {model.count} voxels, bounds {model.bounds()}); "
                         "its contact sheet is the last picture. Your operations are applied ON TOP of it: reshape it "
                         "(carve with c:0, add volume, repaint) or clear it first with {\"op\":\"clear\"} if it is a bad start.")
        else:
            lines.append("\nThe grid is empty: sculpt the whole model." if refs else
                         "\nThe grid is empty and there are no pictures: build it from the description.")
        if refs:
            lines.append("\nThe pictures attached are the references (in the order above)" + (" and the starting model's contact sheet." if model.count else "."))
        elif model.count:
            lines.append("\nThe picture attached is the current model's contact sheet.")
        return "\n".join(lines)

    @staticmethod
    def _map_rows(ix: Indexed, palette: list[str]) -> list[str]:
        index = {c.lower(): i + 1 for i, c in enumerate(palette)}
        lut = ["."] + [KEY_CHARS[index[c.lower()] - 1] if index.get(c.lower(), 99) <= len(KEY_CHARS) else "1" for c in ix.palette]
        return ["".join(lut[int(v)] for v in row) for row in ix.grid]

    @staticmethod
    def _errors_text(result: dict[str, Any]) -> str:
        errs = result.get("errors") or []
        if not errs:
            return "All your operations applied without errors."
        return "These operations FAILED and were skipped:\n" + "\n".join(f"- {e}" for e in errs[:15])

    @staticmethod
    def _silhouette_report(model: VoxelModel, refs: dict) -> str:
        """Where the front silhouette differs from the front reference (placed at origin [0,0])."""
        front = refs["front"][0][1]
        img = np.asarray(ortho(model, "front", 1, shade=False))[..., 3] > 0          # (sy, sx), row 0 = top
        sy, sx = img.shape
        ref = np.zeros((sy, sx), dtype=bool)
        h, w = front.height, front.width
        ref_mask = front.grid > 0
        oy = sy - h                                                                  # origin [0,0] = bottom-left
        ys = slice(max(0, oy), min(sy, oy + h))
        ref[ys, : min(w, sx)] = ref_mask[ys.start - oy: ys.stop - oy, : min(w, sx)]
        missing = ref & ~img
        extra = img & ~ref
        if not missing.any() and not extra.any():
            return "Front silhouette: identical to the front reference."
        rows = []
        for y in range(sy):
            if missing[y].any() or extra[y].any():
                line = "".join("+" if extra[y, x] else ("-" if missing[y, x] else ("#" if img[y, x] else ".")) for x in range(sx))
                rows.append(f"y={sy - 1 - y:3d} {line}")
        return (f"Front silhouette vs the reference: {int(missing.sum())} voxels missing ('-'), {int(extra.sum())} too many ('+'):\n"
                + "\n".join(rows[:64]))
