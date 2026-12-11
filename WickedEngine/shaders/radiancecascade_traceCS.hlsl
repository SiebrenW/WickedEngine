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

RWStructuredBuffer<float4> radiance_out : register(u0);   // this frame, rgb + cell tag
RWStructuredBuffer<float2> depth_out : register(u1);      // this frame, cascade 0 hit distance moments
StructuredBuffer<float4> radiance_prev : register(t0);    // last frame, all cascades
Texture2D<half4> sh_prev : register(t1);                  // last frame's cascade 0 SH (RTAPI hit lighting)
StructuredBuffer<float2> depth_prev : register(t2);       // last frame, cascade 0 hit distance moments
Texture2D<float4> depth_atlas_prev : register(t3);        // last frame's visibility atlas (RTAPI hit lighting)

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

	// Direct light: one light sampled uniformly, scaled by the light count:
	float3 direct = 0;
	const uint light_count = lights().item_count();
	if (light_count > 0)
	{
		const uint light_index = lights().first_item() + rng.next_uint(light_count);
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

		const float NdotL = saturate(dot(L, surface.facenormal));
		if (NdotL > 0 && any(lightColor > 0))
		{
			RayDesc shadowRay;
			shadowRay.Origin = surface.P;
			shadowRay.Direction = L;
			shadowRay.TMin = 0.01;
			shadowRay.TMax = min(dist, 10000);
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
			const float shadow = s.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0 : 1;
			direct = shadow * lightColor * NdotL * light_count / PI;
		}
	}

	// Infinite bounces: last frame's cascade 0 irradiance at the hit (already divided by PI):
	bool valid;
	const float3 indirect = rc_sample_irradiance(sh_prev, depth_atlas_prev, surface.P, surface.facenormal, valid);

	const float3 radiance = (direct + 0.95 * indirect) * surface.albedo + surface.emissiveColor;
	return float4(radiance, 1);
}

#endif // RTAPI

[numthreads(RC_DIR_COUNT, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID)
{
	const uint index = DTid.x;
	if (index >= RC_TEXEL_COUNT)
		return;

	const uint c = index / RC_TEXELS_PER_CASCADE;
	const uint r = index % RC_TEXELS_PER_CASCADE;
	const uint slot_flat = r / RC_DIR_COUNT;
	const uint dir = r % RC_DIR_COUNT;

	const int3 cell = rc_slot_to_cell(rc_slot_unflatten(slot_flat), rc_base(c));
	const float3 P = ((float3)cell + 0.5) * rc_spacing(c);
	const float tag = rc_tag(cell);
	const float3 D = rc_texel_direction(dir);

	RNG rng;
	rng.init(DTid.xx, GetFrame().frame_count);

	float3 L = 0;
	float hit_dist;
	const float4 traced = TraceSegment(P, D, rc_range(c), rng, hit_dist);
	L += traced.rgb;
	if (traced.a < 1)
	{
		// Beyond this segment: the next coarser cascade of the previous frame, or the sky at the top:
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

	const float4 prev = radiance_prev[index];
	const bool history = abs(prev.w - tag) < 0.5;
	if (history)
	{
		L = lerp(prev.rgb, L, RC_TEMPORAL_BLEND);
	}

	radiance_out[index] = float4(L, tag);

	if (c == 0)
	{
		// Visibility: hit distance moments in units of the probe spacing (the index is within cascade 0 here):
		const float d = min(hit_dist, rc_range(0).y) / rc_spacing(0);
		float2 moments = float2(d, d * d);
		if (history)
		{
			moments = lerp(depth_prev[index], moments, RC_TEMPORAL_BLEND);
		}
		depth_out[index] = moments;
	}
}
