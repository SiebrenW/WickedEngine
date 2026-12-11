#ifndef WI_RADIANCECASCADE_HF
#define WI_RADIANCECASCADE_HF

#include "globals.hlsli"
#include "ShaderInterop_RadianceCascade.h"

// Shared addressing and SH helpers for radiance cascades (see ShaderInterop_RadianceCascade.h for the layout).

inline float rc_spacing(uint c)
{
	return GetCamera().rc_spacing * (float)(1u << c);
}

inline int3 rc_base(uint c)
{
	return (int3)floor(GetCamera().position / rc_spacing(c)) - (int)(RC_PROBE_DIM / 2);
}

inline float2 rc_range(uint c)
{
	const float L0 = 2 * GetCamera().rc_spacing;
	const float tmin = L0 * (float)((1u << c) - 1);
	const float tmax = c == RC_CASCADE_COUNT - 1 ? RC_TOP_RANGE : L0 * (float)((1u << (c + 1)) - 1);
	return float2(tmin, tmax);
}

// Toroidal slot of a cell:
inline uint3 rc_cell_to_slot(int3 cell)
{
	const int n = (int)RC_PROBE_DIM;
	return (uint3)(((cell % n) + n) % n);
}

// The cell a slot represents inside the window that starts at base:
inline int3 rc_slot_to_cell(uint3 slot, int3 base)
{
	const int n = (int)RC_PROBE_DIM;
	const int3 d = ((int3)slot - base) % n;
	return base + ((d + n) % n);
}

inline uint rc_slot_flat(uint3 s)
{
	return s.x + s.y * RC_PROBE_DIM + s.z * RC_PROBE_DIM * RC_PROBE_DIM;
}

inline uint3 rc_slot_unflatten(uint i)
{
	return uint3(i % RC_PROBE_DIM, (i / RC_PROBE_DIM) % RC_PROBE_DIM, i / (RC_PROBE_DIM * RC_PROBE_DIM));
}

// Tag of a world cell. 11 bits so it stays exact when stored in half precision.
inline float rc_tag(int3 cell)
{
	const uint h = (uint)cell.x * 73856093u ^ (uint)cell.y * 19349663u ^ (uint)cell.z * 83492791u;
	return (float)(h & 2047u);
}

// Octahedral texel -> unit direction:
inline float3 rc_texel_direction(uint dir)
{
	const float2 uv = (float2)uint2(dir % RC_DIR_DIM, dir / RC_DIR_DIM) + 0.5;
	const float2 e = uv / RC_DIR_DIM * 2 - 1;
	float3 v = float3(e, 1 - abs(e.x) - abs(e.y));
	if (v.z < 0)
	{
		v.xy = (1 - abs(v.yx)) * float2(v.x >= 0 ? 1 : -1, v.y >= 0 ? 1 : -1);
	}
	return normalize(v);
}

// Unit direction -> octahedral coordinates in [-1, 1] (inverse of rc_texel_direction):
inline float2 rc_oct_encode(float3 v)
{
	v /= abs(v.x) + abs(v.y) + abs(v.z);
	float2 e = v.xy;
	if (v.z < 0)
	{
		e = (1 - abs(v.yx)) * float2(v.x >= 0 ? 1 : -1, v.y >= 0 ? 1 : -1);
	}
	return e;
}

inline uint2 rc_depth_tile_origin(uint c, uint3 slot)
{
	return uint2(slot.x + slot.y * RC_PROBE_DIM, c * RC_PROBE_DIM + slot.z) * RC_DEPTH_TILE;
}

// Chebyshev visibility of a point at distance r (in cell spacings) along direction dir from a probe of cascade c:
inline float rc_visibility(Texture2D<float4> depth_atlas, uint c, uint3 slot, float3 dir, float r)
{
	const float2 pixel = (float2)rc_depth_tile_origin(c, slot) + 1 + (rc_oct_encode(dir) * 0.5 + 0.5) * RC_DIR_DIM;
	const float2 uv = pixel / float2(RC_DEPTH_ATLAS_WIDTH, RC_DEPTH_ATLAS_HEIGHT);
	const float2 moments = depth_atlas.SampleLevel(sampler_linear_clamp, uv, 0).xy;
	if (r <= moments.x)
		return 1;
	const float variance = abs(moments.y - moments.x * moments.x);
	const float d = r - moments.x;
	const float chebyshev = variance / (variance + d * d);
	return max(chebyshev * chebyshev * chebyshev, 0); // sharpen
}

// Real SH bands 0 and 1 evaluated at direction d:
inline float4 rc_sh_basis(float3 d)
{
	return float4(0.282095f, 0.488603f * d.y, 0.488603f * d.z, 0.488603f * d.x);
}
static const float RC_SH_TEXEL_WEIGHT = 4.0 * PI / RC_DIR_COUNT; // equal solid angle per texel (approximate for octahedral texels)

inline uint2 rc_sh_pixel(uint c, uint3 slot, uint row)
{
	return uint2(slot.x + slot.y * RC_PROBE_DIM, (c * RC_PROBE_DIM + slot.z) * 4 + row);
}

// Cosine-convolved SH irradiance divided by PI (the convention the shading expects):
inline float3 rc_irradiance(float3 c0, float3 c1, float3 c2, float3 c3, float3 N)
{
	const float A0 = 0.282095f;
	const float A1 = 0.488603f * 2.0f / 3.0f;
	return max(0, A0 * c0 + A1 * (N.y * c1 + N.z * c2 + N.x * c3));
}

// Irradiance of cascade c at P: trilinear over its 8 surrounding probes, weighted by each probe's visibility of P (depth
// moments) and by whether the probe is in front of the surface. Returns false when no probe owns the surrounding cells.
inline bool rc_sample_cascade(Texture2D<half4> sh, Texture2D<float4> depth_atlas, uint c, float3 P, float3 N, out float3 irradiance)
{
	irradiance = 0;
	const int3 base = rc_base(c);
	const float spacing = rc_spacing(c);
	const float3 Pb = P + N * RC_VISIBILITY_NORMAL_BIAS * spacing; // biased point for the visibility test
	const float3 g = P / spacing - 0.5;
	const int3 k0 = (int3)floor(g);
	const float3 f = g - (float3)k0;

	float3 coef[4];
	coef[0] = coef[1] = coef[2] = coef[3] = 0;
	float wsum = 0;
	float coverage = 0; // trilinear weight of owned probes, independent of visibility
	for (uint i = 0; i < 8; ++i)
	{
		const uint3 o = uint3(i, i >> 1, i >> 2) & 1;
		const int3 cell = k0 + (int3)o;
		if (any(cell < base) || any(cell >= base + (int)RC_PROBE_DIM))
			continue;
		const uint3 slot = rc_cell_to_slot(cell);
		if (abs((float)sh.Load(int3(rc_sh_pixel(c, slot, 0), 0)).w - rc_tag(cell)) > 0.5)
			continue; // probe was traced for another cell

		const float3 probePos = ((float3)cell + 0.5) * spacing;
		const float3 toPoint = Pb - probePos;
		const float r = length(toPoint);
		const float3 dir = r > 1e-4 ? toPoint / r : N;

		// Smooth backface weight (probes behind the surface contribute little), then visibility:
		float weight = sqr((dot(-dir, N) + 1) * 0.5) + 0.2;
		weight *= rc_visibility(depth_atlas, c, slot, dir, r / spacing);
		weight = max(weight, 1e-4); // keep the trilinear blend defined where every probe is hidden

		const float3 tw = lerp(1 - f, f, (float3)o);
		const float w = weight * tw.x * tw.y * tw.z;
		for (uint row = 0; row < 4; ++row)
		{
			coef[row] += w * (float3)sh.Load(int3(rc_sh_pixel(c, slot, row), 0)).rgb;
		}
		wsum += w;
		coverage += tw.x * tw.y * tw.z;
	}

	if (coverage < 1e-3 || wsum <= 0)
		return false;
	const float rcp_w = rcp(wsum);
	irradiance = rc_irradiance(coef[0] * rcp_w, coef[1] * rcp_w, coef[2] * rcp_w, coef[3] * rcp_w, N);
	return true;
}

// Irradiance at P from all cascades: the finest cascade that contains P, faded into the next coarser one over its outer
// RC_CASCADE_BLEND_CELLS cells. valid = false outside the top cascade.
inline float3 rc_sample_irradiance(Texture2D<half4> sh, Texture2D<float4> depth_atlas, float3 P, float3 N, out bool valid)
{
	float3 result = 0;
	float remaining = 1;
	for (uint c = 0; c < RC_CASCADE_COUNT && remaining > 0.001; ++c)
	{
		// Distance in cells from P to the edge of the region where all 8 trilinear probes are inside the grid:
		const float3 g = P / rc_spacing(c) - 0.5 - (float3)rc_base(c);
		const float3 edge = min(g, (float)(RC_PROBE_DIM - 1) - g);
		const float w = saturate(min(edge.x, min(edge.y, edge.z)) / RC_CASCADE_BLEND_CELLS);
		if (w <= 0)
			continue;
		float3 irradiance;
		if (!rc_sample_cascade(sh, depth_atlas, c, P, N, irradiance))
			continue; // no history yet for these probes: the coarser cascade covers it
		result += remaining * w * irradiance;
		remaining *= 1 - w;
	}
	valid = remaining < 0.999;
	return valid ? result / (1 - remaining) : 0;
}

#endif // WI_RADIANCECASCADE_HF
