#define TEXTURE_SLOT_NONUNIFORM
#include "globals.hlsli"
#include "raytracingHF.hlsli"
#include "lightingHF.hlsli"
#include "voxelConeTracingHF.hlsli"
#include "radiancecascadeHF.hlsli"

// Radiance cascade trace: one thread per texel = (cascade, probe, direction).
// Each texel traces its cascade's ray segment (cone build: through the VXGI voxel radiance, RTAPI build: scene BVH with
// inline ray queries). A segment miss continues into the next coarser cascade of the PREVIOUS frame, the top cascade
// continues into the sky. The result is blended 50/50 with this texel's previous-frame value.
// One group is one probe: it also builds the probe's shading data from the full radiance (cascades above 0 trace the
// distance before their interval too), the SH projection and the visibility moments, each blended 50/50 with last frame.

RWStructuredBuffer<float4> radiance_out : register(u0);   // this frame, interval radiance rgb + cell tag
RWTexture2D<half4> sh_out : register(u1);                 // this frame, SH of the full radiance, all cascades
RWTexture2D<float2> depth_atlas_out : register(u2);       // this frame, visibility moments, all cascades
StructuredBuffer<float4> radiance_prev : register(t0);    // last frame, interval radiance
Texture2D<half4> sh_prev : register(t1);                  // last frame's SH (temporal blend, RTAPI hit lighting)
Texture2D<float4> depth_atlas_prev : register(t2);        // last frame's visibility (temporal blend, RTAPI hit lighting)

groupshared float3 gs_sh[RC_DIR_COUNT][4];
groupshared float2 gs_depth[RC_DIR_COUNT];

static const float RC_CONE_HALF_ANGLE = 0.25; // ~ the solid angle of one octahedral texel

float3 rc_sky(float3 D)
{
	return IsStaticSky() ? GetStaticSkyColor(D) : GetDynamicSkyColor(D, true, false, true);
}

// Trilinear fetch of the next coarser cascade (previous frame) in direction dir at position P.
float3 rc_sample_upper(uint c, float3 P, uint dir)
{
	const int3 base = rc_base(c);
	const float spacing = rc_spacing(c);
	const float3 g = P / spacing - 0.5;
	const int3 k0 = (int3)floor(g);
	const float3 f = g - (float3)k0;

	float3 sum = 0;
	float wsum = 0;
	for (uint i = 0; i < 8; ++i)
	{
		const uint3 o = uint3(i, i >> 1, i >> 2) & 1;
		const int3 cell = k0 + (int3)o;
		if (any(cell < base) || any(cell >= base + (int)RC_PROBE_DIM))
			continue;
		const float3 tw = lerp(1 - f, f, (float3)o);
		const float w = tw.x * tw.y * tw.z;
		const uint index = c * RC_TEXELS_PER_CASCADE + rc_slot_flat(rc_cell_to_slot(cell)) * RC_DIR_COUNT + dir;
		const float4 e = radiance_prev[index];
		if (abs(e.w - rc_tag(cell)) > 0.5)
			continue;
		sum += w * e.rgb;
		wsum += w;
	}
	return wsum > 1e-3 ? sum / wsum : 0;
}

#ifndef RTAPI

// Cone-traced segment through the VXGI voxel radiance (no ray tracing). Returns rgb radiance and alpha occlusion.
// hit_dist: where the cone becomes half opaque, or the segment end.
float4 TraceSegment(float3 P, float3 D, float2 range, inout RNG rng, out float hit_dist)
{
	half3 color = 0;
	half alpha = 0;
	hit_dist = range.y;

	Texture3D<half4> voxels = bindless_textures3D_half4[descriptor_index(GetFrame().vxgi.texture_radiance)];
	const float voxelSize = GetFrame().vxgi.clipmaps[0].voxelSize * 2; // full extent
	const float voxelSize_rcp = rcp(voxelSize);
	const float coneCoefficient = 2 * tan(RC_CONE_HALF_ANGLE);

	const float3 face_offsets = float3(-D.x > 0 ? 0 : 1, -D.y > 0 ? 2 : 3, -D.z > 0 ? 4 : 5) / (6.0 + DIFFUSE_CONE_COUNT);
	const float3 direction_weights = abs(D);

	float dist = max(range.x, voxelSize);
	while (dist < range.y && alpha < 1)
	{
		const float3 p0 = P + D * dist;
		const float diameter = max(voxelSize, coneCoefficient * dist);
		const float lod = clamp(log2(diameter * voxelSize_rcp), 0, VXGI_CLIPMAP_COUNT - 1);
		const uint clipmap_index = (uint)floor(lod);
		const half clipmap_blend = frac(lod);

		const float3 tc = GetFrame().vxgi.world_to_clipmap(p0, GetFrame().vxgi.clipmaps[clipmap_index]);
		if (!is_saturated(tc))
		{
			dist += diameter; // outside the clipmap at this level: step on
			continue;
		}

		half4 sam = SampleVoxelClipMap(voxels, p0, clipmap_index, diameter, face_offsets, direction_weights);
		if (clipmap_blend > 0 && clipmap_index < VXGI_CLIPMAP_COUNT - 1)
		{
			sam = lerp(sam, SampleVoxelClipMap(voxels, p0, clipmap_index + 1, diameter, face_offsets, direction_weights), clipmap_blend);
		}

		const half a = 1 - alpha;
		color += a * sam.rgb;
		alpha += a * sam.a;
		if (alpha >= 0.5 && hit_dist >= range.y)
		{
			hit_dist = dist;
		}

		dist += diameter;
	}

	return float4(color, alpha);
}

#else

// Ray-traced segment: inline ray query against the scene. A hit is shaded with one sampled light (with a shadow ray)
// plus the previous frame's cascade irradiance at the hit, and returned as opaque radiance.
// hit_dist: the hit distance (shortened for backfaces, so probes inside geometry turn invisible), or the segment end.
float4 TraceSegment(float3 P, float3 D, float2 range, inout RNG rng, out float hit_dist)
{
	hit_dist = range.y;

	RayDesc ray;
	ray.Origin = P;
	ray.Direction = D;
	ray.TMin = range.x;
	ray.TMax = range.y;

	wiRayQuery q;
	q.TraceRayInline(
		scene_acceleration_structure,
		RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
		RAY_FLAG_FORCE_OPAQUE,
		0xFF,
		ray
	);
	while (q.Proceed());
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		return 0;

	hit_dist = q.CommittedRayT();
	if (!q.CommittedTriangleFrontFace())
	{
		hit_dist *= 0.2;
	}

	PrimitiveID prim;
	prim.init();
	prim.primitiveIndex = q.CommittedPrimitiveIndex();
	prim.instanceIndex = q.CommittedInstanceID();
	prim.subsetIndex = q.CommittedGeometryIndex();

	Surface surface;
	surface.init();
	surface.SetBackface(!q.CommittedTriangleFrontFace());
	if (!surface.load(prim, q.CommittedTriangleBarycentrics()))
		return float4(0, 0, 0, 1);

	surface.P = P + D * q.CommittedRayT();
	surface.V = -D;
	surface.update();

	// Direct light: every light's unshadowed contribution is evaluated, one of them is picked in proportion to it and only
	// that one gets a shadow ray (weighted reservoir sampling). Unbiased, and far less noisy than a uniform pick, which
	// made texels near a strong local light flicker between dark and N times too bright.
	float3 unshadowed_sum = 0;
	float weight_sum = 0;
	float3 picked_color = 0;
	float3 picked_L = 0;
	float picked_dist = 0;
	float picked_weight = 0;
	for (uint light_index = lights().first_item(); light_index < lights().end_item(); ++light_index)
	{
		ShaderEntity light = load_entity(light_index);

		float3 L = 0;
		float dist = FLT_MAX;
		float3 lightColor = 0;
		switch (light.GetType())
		{
		case ENTITY_TYPE_DIRECTIONALLIGHT:
			L = light.GetDirection().xyz;
			lightColor = light.GetColor().rgb;
			break;
		case ENTITY_TYPE_POINTLIGHT:
		case ENTITY_TYPE_SPOTLIGHT:
		{
			const float3 toLight = light.position - surface.P;
			const float dist2 = dot(toLight, toLight);
			const float range = light.GetRange();
			if (dist2 >= range * range)
				break;
			dist = sqrt(dist2);
			L = toLight / dist;
			lightColor = light.GetColor().rgb * attenuation_pointlight(dist2, range, light.GetRange2Rcp());
			if (light.GetType() == ENTITY_TYPE_SPOTLIGHT)
			{
				const float spot_factor = dot(L, light.GetDirection());
				lightColor *= attenuation_spotlight(dist2, range, light.GetRange2Rcp(), spot_factor, light.GetAngleScale(), light.GetAngleOffset());
			}
		}
		break;
		default:
			break; // area lights are not sampled here
		}

		const float3 contribution = lightColor * saturate(dot(L, surface.facenormal));
		const float w = dot(contribution, float3(0.2126, 0.7152, 0.0722));
		if (w <= 0)
			continue;
		unshadowed_sum += contribution;
		weight_sum += w;
		if (rng.next_float() * weight_sum < w)
		{
			picked_color = contribution;
			picked_L = L;
			picked_dist = dist;
			picked_weight = w;
		}
	}

	float3 direct = 0;
	if (picked_weight > 0)
	{
		RayDesc shadowRay;
		shadowRay.Origin = surface.P + surface.facenormal * 0.01;
		shadowRay.Direction = picked_L;
		shadowRay.TMin = 0.001;
		shadowRay.TMax = min(picked_dist, 10000);
		wiRayQuery s;
		s.TraceRayInline(
			scene_acceleration_structure,
			RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
			RAY_FLAG_FORCE_OPAQUE |
			RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
			0xFF,
			shadowRay
		);
		while (s.Proceed());
		if (s.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		{
			direct = picked_color * (weight_sum / picked_weight) / PI;
		}
	}

	// Infinite bounces: last frame's cascade irradiance at the hit (already divided by PI):
	bool valid;
	const float3 indirect = rc_sample_irradiance(sh_prev, depth_atlas_prev, surface.P, surface.facenormal, valid);

	const float3 radiance = (direct + 0.95 * indirect) * surface.albedo + surface.emissiveColor;
	return float4(radiance, 1);
}

#endif // RTAPI

[numthreads(RC_DIR_COUNT, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID, uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
	// The dispatch covers RC_TEXEL_COUNT exactly and one group is one probe, so every thread reaches the barriers.
	const uint index = DTid.x;
	const uint c = Gid.x / RC_PROBE_COUNT;
	const uint slot_flat = Gid.x % RC_PROBE_COUNT;
	const uint dir = GI;

	const uint3 slot = rc_slot_unflatten(slot_flat);
	const int3 cell = rc_slot_to_cell(slot, rc_base(c));
	const float spacing = rc_spacing(c);
	const float3 P = ((float3)cell + 0.5) * spacing;
	const float tag = rc_tag(cell);
	const float3 D = rc_texel_direction(dir);
	const float2 range = rc_range(c);

	RNG rng;
	rng.init(uint2(index, c), GetFrame().frame_count);

	// Interval radiance, merged with the next coarser cascade (or the sky):
	float hit_dist;
	const float4 traced = TraceSegment(P, D, range, rng, hit_dist);
	float3 L = traced.rgb;
	if (traced.a < 1)
	{
		float3 beyond;
		if (c + 1 < RC_CASCADE_COUNT)
		{
			beyond = rc_sample_upper(c + 1, P, dir);
		}
		else
		{
			beyond = rc_sky(D);
		}
		L += (1 - traced.a) * beyond;
	}
	L = min(max(L, 0), RC_RADIANCE_MAX);

	// Full radiance for shading: above cascade 0 the interval starts away from the probe, trace the distance before it too:
	float3 F = L;
	if (c > 0)
	{
		float near_hit;
		const float4 near = TraceSegment(P, D, float2(0, range.x), rng, near_hit);
		F = min(max(near.rgb + (1 - near.a) * L, 0), RC_RADIANCE_MAX);
		if (near_hit < range.x)
		{
			hit_dist = near_hit;
		}
	}

	const float4 prev = radiance_prev[index];
	if (abs(prev.w - tag) < 0.5)
	{
		L = lerp(prev.rgb, L, RC_TEMPORAL_BLEND);
	}
	radiance_out[index] = float4(L, tag);

	// Shading data of this probe, with history only if last frame's probe in this slot was the same cell:
	const bool history = abs((float)sh_prev[rc_sh_pixel(c, slot, 0)].w - tag) < 0.5;

	const float4 basis = rc_sh_basis(D) * RC_SH_TEXEL_WEIGHT;
	gs_sh[GI][0] = F * basis.x;
	gs_sh[GI][1] = F * basis.y;
	gs_sh[GI][2] = F * basis.z;
	gs_sh[GI][3] = F * basis.w;

	const uint2 tile = rc_depth_tile_origin(c, slot);
	const uint2 texel = tile + 1 + uint2(dir % RC_DIR_DIM, dir / RC_DIR_DIM);
	const float d = min(hit_dist / spacing, RC_DEPTH_MAX);
	float2 moments = float2(d, d * d);
	if (history)
	{
		moments = lerp(depth_atlas_prev[texel].xy, moments, RC_TEMPORAL_BLEND);
	}
	gs_depth[GI] = moments;
	GroupMemoryBarrierWithGroupSync();

	if (GI < 4)
	{
		float3 sum = 0;
		for (uint i = 0; i < RC_DIR_COUNT; ++i)
		{
			sum += gs_sh[i][GI];
		}
		const uint2 pixel = rc_sh_pixel(c, slot, GI);
		if (history)
		{
			sum = lerp((float3)sh_prev[pixel].rgb, sum, RC_TEMPORAL_BLEND);
		}
		sh_out[pixel] = half4(sum, GI == 0 ? tag : 0);
	}

	depth_atlas_out[texel] = moments;

	// Visibility atlas border: mirror across each octahedral edge, corners take the opposite corner.
	const uint N = RC_DIR_DIM;
	if (GI < 4 * N + 4)
	{
		uint2 dst;
		uint2 src;
		const uint k = GI % N;
		if (GI < N)
		{
			dst = uint2(1 + k, 0);
			src = uint2(N - 1 - k, 0);
		}
		else if (GI < 2 * N)
		{
			dst = uint2(1 + k, N + 1);
			src = uint2(N - 1 - k, N - 1);
		}
		else if (GI < 3 * N)
		{
			dst = uint2(0, 1 + k);
			src = uint2(0, N - 1 - k);
		}
		else if (GI < 4 * N)
		{
			dst = uint2(N + 1, 1 + k);
			src = uint2(N - 1, N - 1 - k);
		}
		else
		{
			const uint corner = GI - 4 * N;
			dst = uint2(corner & 1 ? N + 1 : 0, corner & 2 ? N + 1 : 0);
			src = uint2(corner & 1 ? 0 : N - 1, corner & 2 ? 0 : N - 1);
		}
		depth_atlas_out[tile + dst] = gs_depth[src.y * N + src.x];
	}
}
