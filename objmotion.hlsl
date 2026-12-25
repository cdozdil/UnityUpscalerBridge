// objmotion.hlsl: object motion for games whose shaders draw none (Beat Saber, objmotion.cpp). URP's motion vectors
// hold camera motion only; for each pixel the view-space position is rebuilt from depth (as mvrebuild.hlsl does) and
// tested against the moving objects' boxes in their own space. The first box that holds it gives the pixel that
// object's rigid motion: current view -> its previous place, seen from last frame's camera. Compiled with fxc (cs_5_0)
// into objmotion_cs.h by build.bat.

cbuffer Constants : register(b0) {
    float4 P0;          // current GPU projection (no jitter): P00, P02, P11, P12
    float4 P1;          // P22, P23, P32, unused
    float4 Q0, Q1, Q3;  // previous GPU projection (no jitter), rows 0, 1 and 3
    float4 Mirror;      // the mirror floor: a view position's height above it (none: far above)
    float4 R0, R1, R2;  // view -> the same mirrored at the floor
    uint width, height, count, solid;  // solid: objects without the walls, which come last
};

Texture2D<float> Depth : register(t0);
Texture2D<float2> Motion : register(t1);
// Per object, 8 rows: current view -> object space (rows 0-2), current view -> previous view (rows 0-2), box min
// (w: 1 = new, no previous place), box max
StructuredBuffer<float4> Objects : register(t2);
Texture2D<float2> Before : register(t3);  // last frame's OutMoving (unbound reads 0)
RWTexture2D<float2> OutMotion : register(u0);
// For the correction after the upscaler (rectify.hlsl). x: an object's own speed on screen, 1: 3 pixels a frame or more;
// y: the same, falling slowly once the object has gone
RWTexture2D<unorm float2> OutMoving : register(u1);

// Motion that leads off the picture: upscalers take such a pixel as new, with no history.
static const float kNoHistory = 4.0;

// Whether a fast object was within a pixel of here last frame.
bool FastBefore(int2 at) {
    float speed = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            speed = max(speed, Before.Load(int3(at + int2(x, y), 0)).x);  // outside the texture: 0
    return speed > 0.5;
}

// The speed (as OutMoving's) of an object whose reflection in the mirror floor is seen at view position `view`: the
// line of sight, mirrored, hits its box behind the floor. The floor has depth and motion of its own there, so the
// reflection only gets the correction.
float Reflected(float4 view) {
    float3 from = float3(R0.w, R1.w, R2.w);
    float3 along = float3(dot(R0, view), dot(R1, view), dot(R2, view)) - from;
    for (uint i = 0; i < solid; i++) {
        uint b = i * 8;
        float3 o = float3(dot(Objects[b], float4(from, 1.0)), dot(Objects[b + 1], float4(from, 1.0)),
                          dot(Objects[b + 2], float4(from, 1.0)));
        float3 d = float3(dot(Objects[b].xyz, along), dot(Objects[b + 1].xyz, along), dot(Objects[b + 2].xyz, along));
        float3 t0 = (Objects[b + 6].xyz - o) / d, t1 = (Objects[b + 7].xyz - o) / d;
        float3 a = min(t0, t1), z = max(t0, t1);
        float enter = max(max(a.x, a.y), max(a.z, 1.0)), leave = min(z.x, min(z.y, z.z));
        if (enter >= leave)
            continue;
        float4 now = float4(from + along * enter, 1.0);
        float4 prev = float4(dot(Objects[b + 3], now), dot(Objects[b + 4], now), dot(Objects[b + 5], now), 1.0);
        float3 c = float3(dot(Q0, now), dot(Q1, now), dot(Q3, now)), p = float3(dot(Q0, prev), dot(Q1, prev), dot(Q3, prev));
        if (Objects[b + 6].w > 0.5 || c.z <= 0.0 || p.z <= 0.0)
            return 1.0;
        return saturate(length((c.xy / c.z - p.xy / p.z) * 0.5 * float2(width, height)) / 3.0);
    }
    return 0.0;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    float2 mv = Motion[id.xy];
    float z = Depth[id.xy], moving = 0.0, reflected = 0.0;
    bool object = false;
    if (z > 0.0 && count > 0) {  // reversed Z: 0 is the far plane (sky)
        float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        float vz = P1.y / (z * P1.z - P1.x);
        float w = P1.z * vz;
        float4 view = float4((ndc.x * w - P0.y * vz) / P0.x, (ndc.y * w - P0.w * vz) / P0.z, vz, 1.0);
        for (uint i = 0; i < count; i++) {
            uint b = i * 8;
            float3 local = float3(dot(Objects[b], view), dot(Objects[b + 1], view), dot(Objects[b + 2], view));
            if (any(local < Objects[b + 6].xyz) || any(local > Objects[b + 7].xyz))
                continue;
            object = true;
            if (Objects[b + 6].w > 0.5) {
                mv = kNoHistory, moving = 1.0;
                break;
            }
            float4 prev = float4(dot(Objects[b + 3], view), dot(Objects[b + 4], view), dot(Objects[b + 5], view), 1.0);
            float3 clip = float3(dot(Q0, prev), dot(Q1, prev), dot(Q3, prev));
            if (clip.z > 0.0) {
                float2 d = ndc - clip.xy / clip.z;
                float2 own = float2(0.5 * d.x, -0.5 * d.y);  // URP's encoding: UV units, current minus previous, v down
                moving = saturate(length((own - mv) * float2(width, height)) / 3.0);
                mv = own;
            }
            break;
        }
        if (!object && dot(Mirror, view) < 0.3)
            reflected = Reflected(view);
    }
    // What a fast object has just uncovered: FSR 4 kept showing the object there for 15 frames
    if (!object && FastBefore(int2(id.xy) - int2(round(mv * float2(width, height)))))
        mv = kNoHistory;
    OutMotion[id.xy] = mv;
    OutMoving[id.xy] = float2(moving, max(max(moving, reflected), Before[id.xy].y - 1.0 / 24.0));
}
