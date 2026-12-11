#ifndef WI_SHADERINTEROP_RADIANCECASCADE_H
#define WI_SHADERINTEROP_RADIANCECASCADE_H

#include "ShaderInterop.h"

// World-space radiance cascades.
// Cascade c has probes at spacing base * 2^c and rays covering [L0 * (2^c - 1), L0 * (2^(c+1) - 1)] with L0 = 2 * base,
// so every cascade continues where the finer one ends. Probe grids are centered on the camera and wrap toroidally:
// each texel stores a tag of the world cell it currently represents, so cells that scroll in start without history.

static const uint RC_CASCADE_COUNT = 3;
static const uint RC_PROBE_DIM = 16;                                  // probes per axis per cascade
static const uint RC_PROBE_COUNT = RC_PROBE_DIM * RC_PROBE_DIM * RC_PROBE_DIM;
static const uint RC_DIR_DIM = 8;                                     // octahedral direction texels per axis per probe
static const uint RC_DIR_COUNT = RC_DIR_DIM * RC_DIR_DIM;
static const uint RC_TEXELS_PER_CASCADE = RC_PROBE_COUNT * RC_DIR_COUNT;
static const uint RC_TEXEL_COUNT = RC_CASCADE_COUNT * RC_TEXELS_PER_CASCADE;

static const float RC_TEMPORAL_BLEND = 0.5;  // weight of this frame's result, the rest is last frame's value of the same texel
static const float RC_RADIANCE_MAX = 64.0;   // clamp against fireflies before storing
static const float RC_TOP_RANGE = 1000.0;    // ray length of the last cascade; misses there take the sky

// Shading: every cascade also keeps the full radiance of its probes (its interval plus a short trace that covers the
// distance before the interval), projected to SH bands 0-1. A shading point takes the finest cascade that contains it and
// fades to the next coarser one over the last RC_CASCADE_BLEND_CELLS cells, so GI is continuous out to the top cascade.
// SH texture: width = PROBE_DIM^2 (x + y * DIM), height = CASCADES * PROBE_DIM * 4 ((c * DIM + z) * 4 + coefficient row).
// Row 0 of each probe also stores the probe's cell tag in alpha.
static const uint RC_SH_WIDTH = RC_PROBE_DIM * RC_PROBE_DIM;
static const uint RC_SH_HEIGHT = RC_CASCADE_COUNT * RC_PROBE_DIM * 4;
static const float RC_CASCADE_BLEND_CELLS = 2.0;

// Probe visibility: per direction hit distance moments (mean, mean^2) of the full ray, in units of the cascade's spacing,
// stored in an atlas of DIR_DIM^2 octahedral tiles with a 1 texel border so hardware bilinear filtering works.
// Atlas tile (x + y * DIM, c * DIM + z) belongs to probe slot (x, y, z) of cascade c, like the SH texture.
static const uint RC_DEPTH_TILE = RC_DIR_DIM + 2;
static const uint RC_DEPTH_ATLAS_WIDTH = RC_PROBE_DIM * RC_PROBE_DIM * RC_DEPTH_TILE;
static const uint RC_DEPTH_ATLAS_HEIGHT = RC_CASCADE_COUNT * RC_PROBE_DIM * RC_DEPTH_TILE;
static const float RC_DEPTH_MAX = 4.0;               // hit distances are clamped to this many cell spacings
static const float RC_VISIBILITY_NORMAL_BIAS = 0.25; // shading point offset along the normal, in cell spacings

#endif // WI_SHADERINTEROP_RADIANCECASCADE_H
