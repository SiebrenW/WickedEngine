#include "globals.hlsli"
#include "radiancecascadeHF.hlsli"

// Projects this frame's cascade 0 probe radiance onto SH bands 0-1, which the shading interpolates.
// One group per probe, one thread per direction texel.

StructuredBuffer<float4> radiance : register(t0);
RWTexture2D<half4> sh : register(u0);

groupshared float3 parts[RC_DIR_COUNT][4];

[numthreads(RC_DIR_COUNT, 1, 1)]
void main(uint3 Gid : SV_GroupID, uint GI : SV_GroupIndex)
{
	const uint probe = Gid.x;
	const uint first = probe * RC_DIR_COUNT; // cascade 0 is at the start of the buffer
	const float3 L = radiance[first + GI].rgb;
	const float4 basis = rc_sh_basis(rc_texel_direction(GI)) * RC_SH_TEXEL_WEIGHT;
	parts[GI][0] = L * basis.x;
	parts[GI][1] = L * basis.y;
	parts[GI][2] = L * basis.z;
	parts[GI][3] = L * basis.w;
	GroupMemoryBarrierWithGroupSync();

	if (GI < 4)
	{
		float3 sum = 0;
		for (uint i = 0; i < RC_DIR_COUNT; ++i)
		{
			sum += parts[i][GI];
		}
		const float tag = GI == 0 ? radiance[first].w : 0;
		sh[rc_sh_pixel(rc_slot_unflatten(probe), GI)] = half4(sum, tag);
	}
}
