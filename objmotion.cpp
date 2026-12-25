// objmotion.cpp: object motion for Beat Saber, whose shaders draw no motion vectors (URP's hold camera motion only).
// The moving gameplay objects register themselves as they update (notes, bombs and chain links, cut debris, walls,
// sabers); when the camera renders, each one's transform this frame and last gives a rigid motion, and a box in its own
// space says which depth pixels are it. objmotion.hlsl writes that motion into the upscaler's motion vectors per eye.
// How it works: docs/DESIGN.md, "Object motion from transforms (Beat Saber)".
#include "bridge.h"
#include "unity.h" // GetMatrix, ToMat
#include "objmotion_cs.h" // kObjMotionCs: objmotion.hlsl, compiled by build.bat
#include <unordered_map>
#include <vector>

enum Kind : int
{
    kSaber,
    kNote,
    kDebris,
    kObstacle,
    kKinds
};
static const char* const kKindNames[kKinds] = { "saber", "note", "debris", "wall" };
// Boxes in the object's own space (its transform's scale included): a note cube is 0.5 across at scale 1, a debris
// half sits around its transform (the mesh offset by its centroid), a saber is the line through its handle and blade.
constexpr float kNoteHalf = 0.33f, kDebrisHalf = 0.42f, kSaberRadius = 0.06f, kWallMargin = 0.06f;
// A pooled object reused elsewhere in one frame moves this far: no motion then (notes fly in fast but far away).
constexpr double kTeleport = 3.0;

static struct
{
    size_t noteTransform;          // NoteController._noteTransform
    size_t stretchable, bounds;    // ObstacleController._stretchableObstacle, StretchableObstacle._bounds
    size_t bladeTop, bladeBottom, handle; // Saber's Transforms
    size_t cachedPtr;              // UnityEngine.Object.m_CachedPtr
    Managed frameCount, transformOf, positionOf;
    const MethodInfo* localToWorld; // Transform.localToWorldMatrix
    const MethodInfo* resolveMirror; // Mirror.ResolveActiveMirror, optional
    size_t mirrorPlane;              // Mirror._reflectionPlaneTransform
    void* original[5];
    bool installed;
    // main thread
    std::vector<std::pair<void*, int>> registered; // updated since the last frame was taken
    int frame = -1;
    double mirror[4]; // this frame's mirror floor (world: normal, distance), if hasMirror
    bool hasMirror;
    unsigned fills;
} g_om;

struct Tracked
{
    Mat4 cur, prev;
    float box[6]; // min, max
    int frame = -10, kind = -1;
    bool hasPrev;
};
static std::unordered_map<void*, Tracked> g_tracked; // main thread
static std::vector<void*> g_current;                // main thread: this frame's, by kind

static void Register(void* object, int kind)
{
    if (g_om.registered.size() > 4096) // no camera took them (menus): keep the newest only
        g_om.registered.clear();
    g_om.registered.emplace_back(object, kind);
}
static void PreNote(void* self, void*, void*, void*) { Register(self, kNote); }
static void PreDebris(void* self, void*, void*, void*) { Register(self, kDebris); }
static void PreObstacle(void* self, void*, void*, void*) { Register(self, kObstacle); }
static void PreSaber(void* self, void*, void*, void*) { Register(self, kSaber); }

static void* OmNative(void* object)
{
    return object ? *reinterpret_cast<void**>(static_cast<uint8_t*>(object) + g_om.cachedPtr) : nullptr;
}

static bool Live(void* object) { return OmNative(object) != nullptr; } // destroyed objects keep a null pointer

static void Apply(const Mat4 m, const double p[3], double out[3])
{
    for (int r = 0; r < 3; r++)
        out[r] = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
}

// Main thread: the object's transform now and its box; false if gone or unreadable.
static bool ReadObject(void* object, int kind, Mat4 now, float box[6])
{
    if (!Live(object))
        return false;
    auto* o = static_cast<uint8_t*>(object);
    void* transform = nullptr;
    if (kind == kNote)
        transform = *reinterpret_cast<void**>(o + g_om.noteTransform);
    else if (kind == kObstacle)
    {
        void* stretchable = *reinterpret_cast<void**>(o + g_om.stretchable);
        if (!Live(stretchable))
            return false;
        transform = CallManaged<void*>(g_om.transformOf, stretchable);
        auto* b = reinterpret_cast<const float*>(static_cast<uint8_t*>(stretchable) + g_om.bounds); // center, extents
        for (int i = 0; i < 3; i++)
            box[i] = b[i] - b[3 + i] - kWallMargin, box[3 + i] = b[i] + b[3 + i] + kWallMargin;
    }
    else
        transform = CallManaged<void*>(g_om.transformOf, object);
    if (!Live(transform))
        return false;
    float m[16];
    GetMatrix(g_om.localToWorld, transform, m);
    ToMat(m, now, false);
    if (kind == kNote || kind == kDebris)
    {
        float h = kind == kNote ? kNoteHalf : kDebrisHalf;
        box[0] = box[1] = box[2] = -h, box[3] = box[4] = box[5] = h;
    }
    else if (kind == kSaber)
    { // the line through handle, blade bottom and top, in the saber's space
        Mat4 inv;
        if (!Invert(now, inv))
            return false;
        box[0] = box[1] = box[2] = 1e30f, box[3] = box[4] = box[5] = -1e30f;
        for (size_t field : { g_om.handle, g_om.bladeBottom, g_om.bladeTop })
        {
            void* t = *reinterpret_cast<void**>(o + field);
            if (!Live(t))
                return false;
            float p[3] = {};
            CallManaged<void>(g_om.positionOf, OmNative(t), p);
            double w[3] = { p[0], p[1], p[2] }, l[3];
            Apply(inv, w, l);
            for (int i = 0; i < 3; i++)
                box[i] = (std::min)(box[i], float(l[i]) - kSaberRadius),
                box[3 + i] = (std::max)(box[3 + i], float(l[i]) + kSaberRadius);
        }
    }
    return true;
}

// Main thread: the mirror the game renders reflections for (MirrorRendererFeature: its plane's position and up).
static void ReadMirror()
{
    g_om.hasMirror = false;
    if (!g_om.resolveMirror)
        return;
    auto* mirror = reinterpret_cast<uint8_t* (*)(const MethodInfo*)>(Code(g_om.resolveMirror))(g_om.resolveMirror);
    void* plane = Live(mirror) ? *reinterpret_cast<void**>(mirror + g_om.mirrorPlane) : nullptr;
    if (!Live(plane))
        return;
    float m[16];
    Mat4 world;
    GetMatrix(g_om.localToWorld, plane, m);
    ToMat(m, world, false);
    double n[3] = { world[0][1], world[1][1], world[2][1] };
    double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(length > 1e-6))
        return;
    g_om.mirror[3] = 0.0;
    for (int i = 0; i < 3; i++)
        g_om.mirror[i] = n[i] / length, g_om.mirror[3] -= g_om.mirror[i] * world[i][3];
    g_om.hasMirror = true;
}

// Main thread, once per frame: what updated since the last frame, read now (as it renders).
static void TakeFrame(int frame)
{
    auto& reg = g_om.registered;
    std::sort(reg.begin(), reg.end());
    reg.erase(std::unique(reg.begin(), reg.end()), reg.end());
    g_current.clear();
    for (auto [object, kind] : reg)
    {
        Tracked& t = g_tracked[object];
        Mat4 now;
        float box[6];
        if (!ReadObject(object, kind, now, box))
        {
            g_tracked.erase(object);
            continue;
        }
        bool consecutive = t.frame == frame - 1 && t.kind == kind;
        if (consecutive)
            memcpy(t.prev, t.cur, sizeof(Mat4));
        memcpy(t.cur, now, sizeof(Mat4));
        memcpy(t.box, box, sizeof box);
        t.hasPrev = consecutive;
        if (consecutive)
        {
            double dx = now[0][3] - t.prev[0][3], dy = now[1][3] - t.prev[1][3], dz = now[2][3] - t.prev[2][3];
            t.hasPrev = dx * dx + dy * dy + dz * dz < kTeleport * kTeleport;
        }
        t.frame = frame, t.kind = kind;
        if (!t.hasPrev) // new (a cut note's halves), or a pooled one reused: no motion known, no history (the shader)
            memcpy(t.prev, t.cur, sizeof(Mat4));
        g_current.push_back(object);
    }
    reg.clear();
    for (auto it = g_tracked.begin(); it != g_tracked.end();)
        it = it->second.frame < frame ? g_tracked.erase(it) : std::next(it);
    // First box that holds a pixel wins: sabers before notes (a blade through a cube), walls last (the largest).
    std::stable_sort(g_current.begin(), g_current.end(),
                     [](void* a, void* b) { return g_tracked[a].kind < g_tracked[b].kind; });
}

bool FillObjectMotion(ObjectMotion& out, unsigned views, const Mat4* proj, const Mat4* view, const Mat4* prevProj,
                      const Mat4* prevView)
{
    out.views = out.count = 0;
    if (!g_om.installed || !g_opt.objectMotion || g_disabled || !views)
        return false;
    int frame = CallManaged<int>(g_om.frameCount);
    if (frame != g_om.frame)
        g_om.frame = frame, TakeFrame(frame), ReadMirror();
    unsigned n = static_cast<unsigned>((std::min)(g_current.size(), size_t { kMaxMovers }));
    if (!n)
        return false;
    views = (std::min)(views, 2u);
    for (unsigned v = 0; v < views; v++)
    {
        Mat4 invView;
        if (!Invert(view[v], invView))
            return false;
        const Mat4 &p = proj[v], &pp = prevProj[v];
        float p0[4] = { float(p[0][0]), float(p[0][2]), float(p[1][1]), float(p[1][2]) };
        float p1[4] = { float(p[2][2]), float(p[2][3]), float(p[3][2]), 0.0f };
        memcpy(out.p0[v], p0, sizeof p0), memcpy(out.p1[v], p1, sizeof p1);
        for (int i = 0; i < 3; i++)
            for (int c = 0; c < 4; c++)
                out.q[v][i * 4 + c] = float(pp[i == 2 ? 3 : i][c]);
        // The mirror floor in view space, and the matrix that mirrors view positions at it
        for (int c = 0; c < 4; c++)
        {
            double d = 0.0;
            for (int r = 0; r < 4; r++)
                d += g_om.mirror[r] * invView[r][c];
            out.mirror[v][c] = g_om.hasMirror ? float(d) : c == 3 ? 1e9f : 0.0f; // none: everything is far above it
        }
        Mat4 mirrored;
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                mirrored[r][c] = (r == c ? 1.0 : 0.0) - (r < 3 ? 2.0 * g_om.mirror[r] * g_om.mirror[c] : 0.0);
        MatMul(mirrored, invView, mirrored), MatMul(view[v], mirrored, mirrored);
        for (int i = 0; i < 12; i++)
            out.reflect[v][i] = float(mirrored[i / 4][i % 4]);
        for (unsigned i = 0; i < n; i++)
        {
            const Tracked& t = g_tracked[g_current[i]];
            Mat4 invCur, toLocal, back;
            if (!Invert(t.cur, invCur))
                invCur[0][0] = invCur[1][1] = invCur[2][2] = 0.0; // a degenerate box: matches nothing
            MatMul(invCur, invView, toLocal); // current view -> object space
            MatMul(t.prev, toLocal, back);    // -> where that point was last frame (world)
            MatMul(prevView[v], back, back);  // -> last frame's view
            float(*rows)[4] = out.rows[v] + i * kMoverRows;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 4; c++)
                    rows[r][c] = float(toLocal[r][c]), rows[3 + r][c] = float(back[r][c]);
            for (int c = 0; c < 3; c++)
                rows[6][c] = t.box[c], rows[7][c] = t.box[3 + c];
            rows[6][3] = t.hasPrev ? 0.0f : 1.0f, rows[7][3] = 0.0f;
        }
    }
    out.views = views, out.count = n;
    for (out.solid = 0; out.solid < n && g_tracked[g_current[out.solid]].kind != kObstacle;) // walls come last
        out.solid++;
    if (g_om.fills++ % 900 == 0)
    {
        unsigned counts[kKinds] = {};
        for (unsigned i = 0; i < n; i++)
            counts[g_tracked[g_current[i]].kind]++;
        Log("object motion: %u moving object(s) this frame (%u %s, %u %s, %u %s, %u %s), %u view(s)", n, counts[0],
            kKindNames[0], counts[1], kKindNames[1], counts[2], kKindNames[2], counts[3], kKindNames[3], views);
    }
    return true;
}

void InstallMoverMotion()
{
    void* note = FindClass("", "NoteController");
    void* burst = FindClass("", "BurstSliderGameNoteController");
    void* debris = FindClass("", "NoteDebris");
    void* obstacle = FindClass("", "ObstacleController");
    void* stretchable = FindClass("", "StretchableObstacle");
    void* saber = FindClass("", "Saber");
    if (!note || !debris || !obstacle || !stretchable || !saber)
        return; // not Beat Saber
    bool ok = true;
    g_om.noteTransform = FieldOffset(note, "_noteTransform", false, ok);
    g_om.stretchable = FieldOffset(obstacle, "_stretchableObstacle", false, ok);
    g_om.bounds = FieldOffset(stretchable, "_bounds", false, ok);
    g_om.bladeTop = FieldOffset(saber, "_saberBladeTopTransform", false, ok);
    g_om.bladeBottom = FieldOffset(saber, "_saberBladeBottomTransform", false, ok);
    g_om.handle = FieldOffset(saber, "_handleTransform", false, ok);
    g_om.cachedPtr = FieldOffset(FindClass("UnityEngine", "Object"), "m_CachedPtr", false, ok);
    g_om.frameCount = FindManaged("UnityEngine", "Time", "get_frameCount", 0, "UnityEngine.Time::get_frameCount");
    g_om.transformOf = FindManaged("UnityEngine", "Component", "get_transform", 0, nullptr);
    g_om.positionOf = FindManaged("UnityEngine", "Transform", "get_position_Injected", 2,
                                  "UnityEngine.Transform::get_position_Injected");
    void* transformClass = FindClass("UnityEngine", "Transform");
    g_om.localToWorld = transformClass ? il2cpp.methodFromName(transformClass, "get_localToWorldMatrix", 0) : nullptr;
    if (void* mirror = FindClass("", "Mirror"))
    {
        bool found = true;
        g_om.mirrorPlane = FieldOffset(mirror, "_reflectionPlaneTransform", false, found);
        g_om.resolveMirror = found ? il2cpp.methodFromName(mirror, "ResolveActiveMirror", 0) : nullptr;
    }
    const MethodInfo* updates[5] = { il2cpp.methodFromName(note, "ManualUpdate", 0),
                                     burst ? il2cpp.methodFromName(burst, "ManualUpdate", 0) : nullptr,
                                     il2cpp.methodFromName(debris, "Update", 0),
                                     il2cpp.methodFromName(obstacle, "ManualUpdate", 0),
                                     il2cpp.methodFromName(saber, "ManualUpdate", 0) };
    void (*pre[5])(void*, void*, void*, void*) = { &PreNote, &PreNote, &PreDebris, &PreObstacle, &PreSaber };
    ok = ok && g_om.frameCount.found() && g_om.transformOf.found() && g_om.positionOf.found() && g_om.localToWorld &&
         updates[0] && updates[2] && updates[3] && updates[4];
    for (int i = 0; ok && i < 5; i++)
        if (updates[i])
            ok = PreHook(updates[i], pre[i], &g_om.original[i]);
    g_om.registered.reserve(512);
    g_om.installed = ok;
    Log("object motion from transforms (Beat Saber's notes, bombs, debris, walls, sabers): %s",
        ok ? "available (ObjectMotion)" : "unavailable");
}

bool MoverMotionAvailable() { return g_om.installed; }

// --- Render thread ---
static struct
{
    ID3D11Device* device;
    ID3D11ComputeShader* cs;
    ID3D11Buffer *constants, *objects;
    ID3D11ShaderResourceView* objectsSrv;
    bool failed;
} g_omGpu;

struct OmConstants
{
    float p0[4], p1[4], q[12], mirror[4], reflect[12];
    uint32_t width, height, count, solid;
};

static bool EnsureGpu(ID3D11Device* device)
{
    if (g_omGpu.device == device || g_omGpu.failed)
        return !g_omGpu.failed;
    g_omGpu.device = device;
    D3D11_BUFFER_DESC cb {};
    cb.ByteWidth = sizeof(OmConstants), cb.Usage = D3D11_USAGE_DYNAMIC, cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    D3D11_BUFFER_DESC sb {};
    sb.ByteWidth = kMaxMovers * kMoverRows * 16, sb.Usage = D3D11_USAGE_DYNAMIC;
    sb.BindFlags = D3D11_BIND_SHADER_RESOURCE, sb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    sb.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, sb.StructureByteStride = 16;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv {};
    sv.Format = DXGI_FORMAT_UNKNOWN, sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    sv.Buffer.NumElements = kMaxMovers * kMoverRows;
    g_omGpu.failed = FAILED(device->CreateComputeShader(kObjMotionCs, sizeof(kObjMotionCs), nullptr, &g_omGpu.cs)) ||
                     FAILED(device->CreateBuffer(&cb, nullptr, &g_omGpu.constants)) ||
                     FAILED(device->CreateBuffer(&sb, nullptr, &g_omGpu.objects)) ||
                     FAILED(device->CreateShaderResourceView(g_omGpu.objects, &sv, &g_omGpu.objectsSrv));
    if (g_omGpu.failed)
        Log("object motion: its shader or buffers could not be created on this device, off");
    return !g_omGpu.failed;
}

static DXGI_FORMAT DepthView(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
        return DXGI_FORMAT_R16_UNORM;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

static DXGI_FORMAT MotionView(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
        return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
        return DXGI_FORMAT_R32G32_FLOAT;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

bool ApplyObjectMotion(ID3D11DeviceContext* ctx, const ObjectMotion& m, unsigned view, ID3D11Texture2D* depth,
                       ID3D11Texture2D* mv, ID3D11Texture2D* out, ID3D11Texture2D* moving,
                       ID3D11Texture2D* before)
{
    if (view >= m.views || !m.count || !depth || !mv || !out || !moving)
        return false;
    ID3D11Device* device = nullptr;
    ctx->GetDevice(&device);
    device->Release(); // the context keeps it alive
    if (!EnsureGpu(device))
        return false;
    D3D11_TEXTURE2D_DESC dd, md;
    depth->GetDesc(&dd), mv->GetDesc(&md);
    DXGI_FORMAT df = DepthView(dd.Format), mf = MotionView(md.Format);
    static bool formatLogged; // render thread
    if (df == DXGI_FORMAT_UNKNOWN || mf == DXGI_FORMAT_UNKNOWN)
    {
        if (!formatLogged && (formatLogged = true))
            Log("object motion: depth format %d / motion format %d not handled, off", dd.Format, md.Format);
        return false;
    }
    D3D11_MAPPED_SUBRESOURCE map;
    if (FAILED(ctx->Map(g_omGpu.constants, 0, D3D11_MAP_WRITE_DISCARD, 0, &map)))
        return false;
    auto* c = static_cast<OmConstants*>(map.pData);
    memcpy(c->p0, m.p0[view], sizeof c->p0), memcpy(c->p1, m.p1[view], sizeof c->p1), memcpy(c->q, m.q[view], sizeof c->q);
    c->width = md.Width, c->height = md.Height, c->count = m.count, c->solid = m.solid;
    memcpy(c->mirror, m.mirror[view], sizeof c->mirror), memcpy(c->reflect, m.reflect[view], sizeof c->reflect);
    ctx->Unmap(g_omGpu.constants, 0);
    if (FAILED(ctx->Map(g_omGpu.objects, 0, D3D11_MAP_WRITE_DISCARD, 0, &map)))
        return false;
    memcpy(map.pData, m.rows[view], size_t { m.count } * kMoverRows * 16);
    ctx->Unmap(g_omGpu.objects, 0);
    D3D11_SHADER_RESOURCE_VIEW_DESC sv {};
    sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D, sv.Texture2D.MipLevels = 1;
    D3D11_UNORDERED_ACCESS_VIEW_DESC uv {};
    uv.Format = mf, uv.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    ID3D11ShaderResourceView *depthSrv = nullptr, *mvSrv = nullptr, *beforeSrv = nullptr;
    ID3D11UnorderedAccessView *outUav = nullptr, *movingUav = nullptr;
    sv.Format = df;
    bool ok = SUCCEEDED(device->CreateShaderResourceView(depth, &sv, &depthSrv));
    sv.Format = mf;
    ok = ok && SUCCEEDED(device->CreateShaderResourceView(mv, &sv, &mvSrv)) &&
         SUCCEEDED(device->CreateUnorderedAccessView(out, &uv, &outUav));
    uv.Format = sv.Format = DXGI_FORMAT_R8G8_UNORM;
    ok = ok && SUCCEEDED(device->CreateUnorderedAccessView(moving, &uv, &movingUav)) &&
         (!before || SUCCEEDED(device->CreateShaderResourceView(before, &sv, &beforeSrv)));
    if (ok)
    {
        ID3D11ComputeShader* oldCs = nullptr;
        ID3D11ShaderResourceView* oldSrv[4] {};
        ID3D11UnorderedAccessView *oldUav[2] {}, *newUav[2] = { outUav, movingUav };
        ID3D11Buffer* oldCb = nullptr;
        ctx->CSGetShader(&oldCs, nullptr, nullptr);
        ctx->CSGetShaderResources(0, 4, oldSrv);
        ctx->CSGetUnorderedAccessViews(0, 2, oldUav);
        ctx->CSGetConstantBuffers(0, 1, &oldCb);
        ID3D11ShaderResourceView* srv[4] = { depthSrv, mvSrv, g_omGpu.objectsSrv, beforeSrv };
        ctx->CSSetShader(g_omGpu.cs, nullptr, 0);
        ctx->CSSetShaderResources(0, 4, srv);
        ctx->CSSetUnorderedAccessViews(0, 2, newUav, nullptr);
        ctx->CSSetConstantBuffers(0, 1, &g_omGpu.constants);
        ctx->Dispatch((md.Width + 7) / 8, (md.Height + 7) / 8, 1);
        ctx->CSSetShader(oldCs, nullptr, 0);
        ctx->CSSetShaderResources(0, 4, oldSrv);
        ctx->CSSetUnorderedAccessViews(0, 2, oldUav, nullptr);
        ctx->CSSetConstantBuffers(0, 1, &oldCb);
        for (IUnknown* u : { static_cast<IUnknown*>(oldCs), static_cast<IUnknown*>(oldSrv[0]),
                             static_cast<IUnknown*>(oldSrv[1]), static_cast<IUnknown*>(oldSrv[2]),
                             static_cast<IUnknown*>(oldSrv[3]),
                             static_cast<IUnknown*>(oldUav[0]), static_cast<IUnknown*>(oldUav[1]),
                             static_cast<IUnknown*>(oldCb) })
            if (u)
                u->Release();
    }
    for (IUnknown* u : { static_cast<IUnknown*>(depthSrv), static_cast<IUnknown*>(mvSrv), static_cast<IUnknown*>(outUav),
                         static_cast<IUnknown*>(movingUav), static_cast<IUnknown*>(beforeSrv) })
        if (u)
            u->Release();
    static bool logged; // render thread
    if (!logged && (logged = true))
        Log("object motion: %s (depth format %d, motion format %d, %ux%u, %u object(s))",
            ok ? "written into the upscaler's motion vectors" : "views could not be created, off", dd.Format,
            md.Format, md.Width, md.Height, m.count);
    return ok;
}
