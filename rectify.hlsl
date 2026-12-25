// rectify.hlsl: the upscaler's output corrected where objects move fast (Beat Saber, ngx.cpp's slices). Notes are shiny:
// flying past, their reflections slide over their faces, which no motion vector describes, and upscalers averaged them
// with last frames' (FSR 4 ignores a reactive mask). Where such an object is, or was lately, the output is held to
// the colours this frame shows around the pixel; edges have both sides' colours there and stay smooth. Compiled with
// fxc (cs_5_0) into rectify_cs.h by build.bat.

cbuffer Constants : register(b0) {
    uint2 outSize, inSize;
    float2 jitter;  // render pixels, as the upscaler gets it
    float2 unused;
};

Texture2D<float4> Upscaled : register(t0);
Texture2D<float4> Color : register(t1);      // the frame the upscaler was given
Texture2D<float2> Moving : register(t2);     // objmotion.hlsl: y: how fast an object is here, or was a few frames ago
RWTexture2D<float4> Dst : register(u0);

groupshared uint gNear;  // the fastest object around this 8x8 group, 0-255

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 t : SV_GroupThreadID, uint index : SV_GroupIndex) {
    float2 scale = float2(inSize) / float2(outSize);
    if (index == 0)
        gNear = 0;
    GroupMemoryBarrierWithGroupSync();
    // 16x16 samples, 4 render pixels apart, around the group's centre
    int2 at = int2((float2(group.xy) * 8.0 + 4.0) * scale) + (int2(t.xy) * 2 - 8) * 4 + 2;
    float near = 0.0;
    for (int i = 0; i < 4; i++) {
        near = max(near, Moving.Load(int3(at + int2(i & 1, i >> 1) * 4, 0)).y);  // outside the texture: 0
    }
    InterlockedMax(gNear, uint(saturate(near * 2.0) * 255.0 + 0.5));  // in full from 1.5 pixels a frame
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy >= outSize)) return;
    float4 color = Upscaled[id.xy];
    if (gNear > 0) {
        int2 c = int2(floor((float2(id.xy) + 0.5) * scale + jitter));
        float3 low = 1e9, high = -1e9;
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                float3 s = Color[clamp(c + int2(x, y), 0, int2(inSize) - 1)].rgb;
                low = min(low, s), high = max(high, s);
            }
        color.rgb = lerp(color.rgb, clamp(color.rgb, low, high), gNear / 255.0);
    }
    Dst[id.xy] = color;
}
