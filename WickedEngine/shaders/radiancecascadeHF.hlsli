#ifndef WI_RADIANCECASCADE_HF
#define WI_RADIANCECASCADE_HF

#include "globals.hlsli"
#include "ShaderInterop_RadianceCascade.h"

// Shared addressing and SH helpers for radiance cascades (see ShaderInterop_RadianceCascade.h for the layout).
// Cascade 0 SH texture: width = PROBE_DIM^2 (x + y * DIM), height = PROBE_DIM * 4 (z * 4 + SH coefficient row).
// Row 0 of each probe also stores the probe's cell tag in alpha.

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

// Real SH bands 0 and 1 evaluated at direction d:
inline float4 rc_sh_basis(float3 d)
{
	return float4(0.282095f, 0.488603f * d.y, 0.488603f * d.z, 0.488603f * d.x);
}
static const float RC_SH_TEXEL_WEIGHT = 4.0 * PI / RC_DIR_COUNT; // equal solid angle per texel (approximate for octahedral texels)

inline uint2 rc_sh_pixel(uint3 slot, uint row)
{
	return uint2(slot.x + slot.y * RC_PROBE_DIM, slot.z * 4 + row);
}

// Cosine-convolved SH irradiance divided by PI (the convention the shading expects):
inline float3 rc_irradiance(float3 c0, float3 c1, float3 c2, float3 c3, float3 N)
{
	const float A0 = 0.282095f;
	const float A1 = 0.488603f * 2.0f / 3.0f;
	return max(0, A0 * c0 + A1 * (N.y * c1 + N.z * c2 + N.x * c3));
}

// Trilinear irradiance at P from the cascade 0 SH texture. valid = false when no probe owns the surrounding cells.
inline float3 rc_sample_irradiance(Texture2D<half4> sh, float3 P, float3 N, out bool valid)
{
	const int3 base = rc_base(0);
	const float spacing = rc_spacing(0);
	const float3 g = P / spacing - 0.5;
	const int3 k0 = (int3)floor(g);
	const float3 f = g - (float3)k0;

	float3 coef[4];
	coef[0] = coef[1] = coef[2] = coef[3] = 0;
	float wsum = 0;
	for (uint i = 0; i < 8; ++i)
	{
		const uint3 o = uint3(i, i >> 1, i >> 2) & 1;
		const int3 cell = k0 + (int3)o;
		if (any(cell < base) || any(cell >= base + (int)RC_PROBE_DIM))
			continue;
		const float3 tw = lerp(1 - f, f, (float3)o);
		const float w = tw.x * tw.y * tw.z;
		const uint3 slot = rc_cell_to_slot(cell);
		if (abs((float)sh.Load(int3(rc_sh_pixel(slot, 0), 0)).w - rc_tag(cell)) > 0.5)
			continue; // probe was traced for another cell
		for (uint r = 0; r < 4; ++r)
		{
			const float3 v = sh.Load(int3(rc_sh_pixel(slot, r), 0)).rgb;
			coef[r] += w * v;
		}
		wsum += w;
	}

	valid = wsum > 1e-3;
	if (!valid)
		return 0;
	const float rcp_w = rcp(wsum);
	return rc_irradiance(coef[0] * rcp_w, coef[1] * rcp_w, coef[2] * rcp_w, coef[3] * rcp_w, N);
}

#endif // WI_RADIANCECASCADE_HF
