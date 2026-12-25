// flipcopy.hlsl: ngx.cpp's slices, upscaling into the eye texture (Beat Saber): the camera's frame and the eye texture
// have opposite UV origins, which URP's final blit flips between; the upscaled frame is turned upright here before it
// is copied in. Compiled with fxc (cs_5_0) into flipcopy_cs.h by build.bat.

Texture2D<float4> Src : register(t0);
RWTexture2D<float4> Dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    Src.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    Dst[id.xy] = Src[uint2(id.x, h - 1 - id.y)];
}
