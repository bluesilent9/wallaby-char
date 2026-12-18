# Wallaby Char

Current development release: **0.2.25**. [Development DEB](https://github.com/bluesilent9/wallaby-char/raw/refs/heads/Development/dist/wallaby-char_0.2.25_all.deb).

Development builds are published on `Development`. The `Stable` branch is reserved for stable releases.

Install the DEB on Ubuntu 26.04 or a compatible distribution and launch
Wallaby Char from the application menu. The configuration and
OpenGL view work without Blender. Blender is needed for Cycles preview and
native .blend export. A locally installed Blender is detected on PATH or in
the Blender Snap. Set WALLABY_BLENDER to use a different executable.

Use the Male and Female buttons to select a body, then configure stature and
BMI. Open Fat Distribution or Muscle Distribution to adjust the tissue budget
for the next build. Female Fat Distribution includes Australian cup letters
from A through Z subject to the model's mass and chest-envelope limits. It
also contains fullness, skin stretch and six breast side profiles.
Height is stored as whole centimetres. Use the height slider to change the
value and the cm and ft/in buttons to change the readout. Feet and inches are
rounded to the nearest inch. Configuration sliders are in alphabetical order.
The mouse wheel scrolls the sidebar without changing controls.
The mass model constrains edits to combinations that fit its compartment
budget. If you switch sex, stature starts at that sex's default.

Selecting a sex displays a live skeleton preview. Changes to sex and stature update the skeleton without running the body solver. Build runs the muscle and soft-tissue stages. Drag with the left mouse button to orbit and scroll to zoom. Choose Male or Female to reveal the configuration. Simple View and Path Tracing are in the main menu Settings popover. Hold Shift and drag up with the left mouse button to move the camera down, or drag down to move it up. The Up and Down keys also pan the camera vertically. The offset is retained when you rebuild.
Path Tracing runs a bounded-resolution Cycles preview on two CPU threads
with a packed indoor HDRI. A one-sample preview appears first, then a
four-sample pass refines it, and the full-resolution 16-sample render finishes
the view. A labelled blurred viewport frame appears during Cycles startup.
These are separate Cycles passes. Camera movement cancels stale work
and shows the interactive OpenGL view until the camera settles. Export writes a
rigged body mesh with deform weights, UVs, and the generated skin material.
When hair is visible, the export also includes the groom bound to the head.

## Anatomy and Poses

The floating sidebar opens at 90% of the viewport height. Its side arrows
cycle through available stages. Drag the title bar to move it, or drag either
horizontal edge to resize it. Right-click the move icon to restore its
default position and height. The editor remembers manual adjustments. The available stages are Anatomy (1), Skin (2), Hair (3), Eyes (4) and Poses (7). Anatomy opens Skin
with a solid light complexion and a live matcap preview. Generate Skin bakes
mesh-aligned pigmentation and roughness and a packed rest-space microstructure
texture for OpenGL and Blender/Cycles. The Anatomy
Defaults button restores the selected sex's original configuration.
After an anatomy build, Skin opens and the character starts in T-pose. Standing and Hands on hips
are still poses. The two walks and two runs prepare one bounded loop in the
background and interpolate samples at the display's frame rate in Simple View.
The selected view mode continues to apply to still poses.

Reconstructed chest tissue uses the solver's tissue and torso fields to
assign attachment weights and keep neighbouring arms independent. The torso
and dependent breast surfaces retain their own boundaries below the
attachment in the anatomy solve, even when those surfaces touch. The
motion solver checks the free underside against the skinned torso before
redistributing pressure across the remaining free tissue.
Motion uses the built rig, two-link inverse kinematics, skinned mesh
deformation, and approximate arm and medial contact. The gait solver gives
the thorax and shoulder girdle separate rotation and partially counter-rotates
the neck. Shoulder motion drives the upper and lateral chest through a graded
pectoral attachment. The free tissue responds to chest rotation and stride
acceleration with damped lag, twist, tilt and stretch. The response stiffens
at higher strain, and a volume constraint compensates for compression.
Walking uses a smaller shoulder excursion than running. Female walk uses a
narrower foot path, a deliberate cadence, a heel-to-toe roll, and a compact arm
swing. Motion is a viewport preview. Blender export writes the neutral rigged build.

The gait profile is informed by [running and walking shoulder kinematics](https://pubmed.ncbi.nlm.nih.gov/19181900/)
and [pelvis and torso kinematics across walking and running speeds](https://pmc.ncbi.nlm.nih.gov/articles/PMC7440644/).
The attachment model draws on [breast fascia dissection](https://pmc.ncbi.nlm.nih.gov/articles/PMC6211786/)
and the delayed response on [running breast–torso coordination](https://pubmed.ncbi.nlm.nih.gov/39266598/).
These are procedural approximations, with no motion-capture calibration for
individual sizes.

## Tissue distribution

The 163 cm standing previews come from full anatomy builds, simplified into
pickable sections. Drag right to rotate anticlockwise or left to rotate
clockwise. Right-click without dragging to restore the selected region's default.
Hover for the region name, then hold the right mouse button and drag
horizontally to shift that region's share. Others lend or receive budget
units evenly where available. The female cup control uses its own volume
curve and changes the residual fat mass without changing the regional shares.
Use Apply to commit the draft or Close to discard it. The Muscle Distribution
panel also holds the mass-limited overall Muscle multiplier.

Bone Size works on the fitted skeleton. The six vertical regions share the
selected height, so making one longer shortens the others within their
allowed ranges. Shoulder, upper-arm, forearm and hand lengths follow the
horizontal arm chain. The fitted frame changes the supported surface used
for the default fat and muscle allocations. Custom allocations are retained
as ratios relative to those fitted defaults.

Fat groups build on published DXA trunk, abdominal, gluteofemoral and limb
measurements. Their subdivisions and the muscle groups are editing controls
over the solver's supported tissue layer. The displayed percentages are
shares of the simulation's budget. [Regional DXA measurements](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DXXAG_H.htm)
and [regional fat and lean analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10634103/) inform the grouping. [Whole-body muscle MRI](https://pubmed.ncbi.nlm.nih.gov/10904038/) informs the broad upper- and lower-body split.

Regenerate the shipped previews from the project directory with
`OPENBLAS_NUM_THREADS=1 python3 preview_tissue.py` after changing the
anatomy or standing-pose physics.

## Skin

The natural complexion slider spans pale to dark skin. All colours enables
hue, saturation and brightness, starting from the selected natural tone.
Unticking it returns to the default tone. Freckles can be enabled separately.
Freckles cover the entire preview surface. The detailed bake varies distribution according to anatomical exposure and excludes non-skin regions. The freckle brush fills its footprint with small spots.
The feature tools paint additional freckles, moles, scars, birthmarks,
redness and blemishes on the surface. Off restores the normal orbit controls.
A brush's diameter starts at 10 cm in model coordinates; Ctrl + scroll changes
it in centimetre steps. Clicking empty space allows orbiting. Reset Skin
Features clears painted marks and optional freckles while preserving the tone.
Generate Skin controls the separate detailed procedural bake. These are synthetic
materials with point-domain macro pigmentation and tiled fine texture, rather
than scanned skin. The detailed material follows the rig and is packed into
Blender export.

## Eyes

The Eyes stage starts with a randomly chosen natural preset and a flat
preview atlas. Select a preset, or enable All colours to control hue,
saturation and brightness. Generate Eyes builds the detailed iris, pupil and
sclera atlas with stromal scattering and character-specific seeded pigment variation. The preset icons use detailed example iris textures. Eye,
mouth and nail regions use anatomical surface labels and retain their
appearance through skin baking and movement. The eye atlas is packed in
Blender export. The viewport gear opens the same persistent render settings
as the main menu.

The skin freckle distribution follows [DermNet's description of ephelides](https://dermnetnz.org/topics/ephelis)
and [the clinical review of sun-induced freckles](https://onlinelibrary.wiley.com/doi/10.1111/pcmr.12232).
Iris colour and detail follow [iris pigmentation and stromal scattering research](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259577/) and the [iris colour classification review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5729215/). The presets approximate natural iris appearance with procedural colour mixtures.

## Hair

Anatomy maps scalp roots on the fitted head and male facial growth regions.
Stage 3 starts with Not set and a randomly chosen natural hair colour. Open
Hairstyles to browse 20 female styles or five male styles plus Not set.
Search by name or tag. Selecting a tile produces a simple translucent,
coloured guide preview. Generate settles the chosen style and bakes its
material, while Close discards changes. The picker clears its filter and
lists the selected style first on reopening. Bald allows scalp stubble.
Tied styles include a translucent elastic preview.

Hover a style tile to see its name, tags, ID, versions and adjustable property.
Hold the right mouse button over the selected tile and drag horizontally
to adjust that property. Release to retain the draft value. Generate commits
the style and value.

Hair Colour unlocks after a hairstyle has been generated. Its natural palette
and optional custom hue, saturation and brightness controls update the
translucent guide preview. Generate bakes the strand pigment, roughness and
coverage and separate scalp texture for the chosen colour. Close restores the
previous style and colour. The editing preview uses Simple View. Static poses
return to the selected renderer after generation, and motion resumes in
Simple View when its frame cache is ready.

Loose styles distribute their guides across the nape and sides. Tied hair retains the band’s exit direction over a short span before gravity takes over. Gravity, bend retention and length constraints act on the guides. Roots
follow the skinned head, and local collision planes follow the posed skin.
Walk and run preview cache the groom animation within the preview memory cap.
Visible hair appears in Cycles and exports as a neutral groom bound to the head.
The Blender file packs the scalp texture and the strand atlas separately.
Blender export does not bake the viewport's hair dynamics.

### Hairstyle library

The shipped `.hair` files live in `hairstyles/` beside the application.
Place additional files in
`${XDG_DATA_HOME:-~/.local/share}/wallaby-char/hairstyles/`.
The app reads both libraries when it builds a character. A higher hairstyle
version replaces the entry with the same ID. Format version is recorded and
displayed while the format is in development.

Each `.hair` file is a UTF-8 JSON object.

- `id` is a UUIDv4 written as 32 lowercase hexadecimal characters. Generate
  it once for a new style and keep it when releasing an update.
- `name` is the display name, `tags` is an array of searchable strings, and
  `sexes` lists `female`, `male`, or both.
- `version` and `format_version` are integers. The shipped adjustable files use version 2.
- `content` names a built-in `recipe` for the guide shape and sets
  `scalp_density` from 0 to 1, `part_offset` from −0.7 to 0.7 (or null),
  and `part_width` from 0.006 to 0.12. Part values are relative to the
  projected head, so the same recipe works across fitted meshes.
- `property` declares one supported recipe parameter with its display label
  and default from 0 to 100. `icon` and `adjust_icon` store cubic Bézier
  strokes as eight numbers per curve, starting with the move-to coordinate.
  Existing version 1 files load with a default length or scalp stubble control.

## Main menu

Generate Character opens the editor on Anatomy. Choose a sex to reveal the
build controls. The floating sidebar scrolls when the controls exceed its
height. The build version is shown at the bottom right of both screens.
Main Menu returns to the launcher. Load Character is reserved for later. Settings
offers Simple View and Path Tracing and writes the selected mode to
`wallaby-char/settings.json` in the user's XDG config directory
when the popover closes.

## Model scope

The builder starts from MB-Lab external body topology and sex-specific
landmarks. It uses a compartment mass budget. The available subcutaneous mass determines the thickness of a distributed layer over the template. The solver uses template anatomy for the underlying lean envelope. Its fat reserve is an application modelling control.

The rigid thorax has twelve paired ribs, a tapered sternum aligned with the first seven cartilage connections, and false ribs that attach to the seventh cartilage. Width, depth and inclination vary with the sex preset. Chest contact and the posterior fit use the same thorax parameters. The rib cage and its continuous collision envelope are approximations.

The female chest uses quasi-static gravity with nonlinear tetrahedral
elements from the FDA VICTRE synthetic phantom. Tissue fractions contribute
different densities and material stiffnesses. There are directional ligament
fibres, a tension-only skin membrane, posterior support with distributed elastic attachments, and a penalty
contact condition derived from the torso. Broader tissue footprints use a wider, smoother posterior fit into the torso. The blend into the torso has a curvature-continuous falloff and is limited by proximity to the underlying torso. The tissue equilibrium includes a repulsive contact force against the fitted upper-arm surface. The extractor keeps nearby arm and chest surfaces separate. For larger volumes, the unloaded lower tissue sits closer to the abdomen. The solver uses the fitted flank and abdomen as contact surfaces so the lower tissue can settle against the torso under gravity. At larger volumes the unloaded tissue extends farther toward the midline and the upper lateral attachment distributes its load over a wider band. The medial contact boundary resists compression and the skin remains separate across the contact line. The deep attachment follows the ribs and remains narrower than the outer tissue volume. The stress-free tissue volume has a curved posterior shell at larger volumes. Its curvature extends through the tetrahedral reference and the solver fixes nodes only within the local pectoral attachment. Free skin responds to gravity, elasticity, and body contact. The large-volume material model gradually increases the adipose fraction in the existing gland and ligament regions while retaining the other labelled layers. It approximates one fat-dominant adult pattern and uses exploratory stiffness and growth parameters. The unloaded tetrahedral reference is regularized before applying loads. Fullness changes the unloaded tissue distribution, tissue stiffness and skin preload. The nominal 1× preset is an engineering reference without population-level material calibration. The skin is reconstructed
from the settled tissue and a neutralized torso field. Volume fitting changes
the unloaded input before the solve. Extracted vertices are never sculpted,
smoothed or rescaled afterwards. The extraction blends the torso and tissue only at their attachment and
represents the midline contact crease at grid resolution. Near the labelled nipple tissue, a local front-contour reconstruction retains detail from the settled tetrahedral surface. The reconstruction
retopologizes the surface and transfers the original rig weights and UVs. The original fitted head, hands, and feet retain their topology above the neck and beyond the wrist and ankle joins. This preserves the facial contours, ears, and gaps between digits.
The UV transfer is approximate. The solver does not simulate cloth. Motion
preview uses a reduced-order response and does not simulate every skin
surface pair. The Blender rig has no built-in secondary-motion solver.

Bust presets are design volumes with a rough fitting-data calibration
near a 75 cm underbust. M and Z are extrapolated. The limit combines
a residual fat budget and an authored tissue envelope that varies with
frame, BMI, fullness and stretch. With defaults at 163 cm, BMI 25
allows through N and BMI 30 is the first setting from BMI 25 to allow Z.
These are limits of the builder's parameterization. The phantom is a
single synthetic subject and the material parameters are exploratory.
https://doi.org/10.1108/09556221111166284

## Sources and license

Adult macromastia composition https://pubmed.ncbi.nlm.nih.gov/11786793/.
Adult gigantomastia morphology https://doi.org/10.1007/s00266-021-02351-y.
Juvenile gigantomastia can have substantial stromal content
https://academic.oup.com/jcem/article/109/7/1765/7558428.


Adult thorax proportions and rib inclination https://pubmed.ncbi.nlm.nih.gov/27444750/ and https://pubmed.ncbi.nlm.nih.gov/16476656/. Young adult reference measurements https://pubmed.ncbi.nlm.nih.gov/31592373/ and https://doi.org/10.1007/s00238-023-02134-5.

Application and adapted MB-Lab anatomy data are provided under AGPL-3.0.
MB-Lab body assets originate with Manuel Bastioni and contributors, via the
CharMorph data distribution. The associated source archive contains the input
geometry and fitting data used to construct the packaged NPZ assets.

Studio Small 09 by Sergej Majboroda, from Poly Haven, is supplied under CC0.
https://polyhaven.com/a/studio_small_09

The six profile descriptions were informed by the Centre for Surgery side
profile chart. The application draws original schematic icons.
https://centreforsurgery.com/different-types-of-breast-shapes/

The packaged chest phantom derives from FDA VICTRE, distributed under CC0.
https://github.com/DIDSR/VICTRE/tree/master/Sample-phantom-data/Hetero
