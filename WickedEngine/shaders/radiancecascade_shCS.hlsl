#include "globals.hlsli"
#include "radiancecascadeHF.hlsli"

// Per cascade 0 probe (one group per probe, one thread per direction texel):
//	- projects this frame's radiance onto SH bands 0-1, which the shading interpolates
//	- writes the hit distance moments into the probe's visibility atlas tile, including the octahedral border

StructuredBuffer<float4> radiance : register(t0);
StructuredBuffer<float2> depth : register(t1);
RWTexture2D<half4> sh : register(u0);
RWTexture2D<float2> depth_atlas : register(u1);

groupshared float3 parts[RC_DIR_COUNT][4];
groupshared float2 shared_depth[RC_DIR_COUNT];

[numthreads(RC_DIR_COUNT, 1, 1)]
void main(uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
	const uint probe = Gid.x;
	const uint first = probe * RC_DIR_COUNT; // cascade 0 is at the start of the buffers
	const uint3 slot = rc_slot_unflatten(probe);

	const float3 L = radiance[first + GI].rgb;
	const float4 basis = rc_sh_basis(rc_texel_direction(GI)) * RC_SH_TEXEL_WEIGHT;
	parts[GI][0] = L * basis.x;
	parts[GI][1] = L * basis.y;
	parts[GI][2] = L * basis.z;
	parts[GI][3] = L * basis.w;
	shared_depth[GI] = depth[first + GI];
	GroupMemoryBarrierWithGroupSync();

	if (GI < 4)
	{
		float3 sum = 0;
		for (uint i = 0; i < RC_DIR_COUNT; ++i)
		{
			sum += parts[i][GI];
		}
		const float tag = GI == 0 ? radiance[first].w : 0;
		sh[rc_sh_pixel(slot, GI)] = half4(sum, tag);
	}

	const uint2 tile = rc_depth_tile_origin(slot);
	depth_atlas[tile + 1 + uint2(GI % RC_DIR_DIM, GI / RC_DIR_DIM)] = shared_depth[GI];

	// Border: mirror across each octahedral edge, corners take the opposite corner.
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
		depth_atlas[tile + dst] = shared_depth[src.y * N + src.x];
	}
}
