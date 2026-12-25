// capture.cpp: consecutive frames' upscaler inputs and output written to files, for tools/frame_compare.py (D3D11).
// Off until a file named UnityUpscalerBridge.capture appears next to the plugin; its text may say "frames=48 eyes=1". The
// textures stay in memory until the last frame is taken, so writing them does not disturb the motion between frames.
// How it works: docs/DESIGN.md, "Frame capture".
#include "bridge.h"
#include <string>
#include <vector>

struct Taken
{
    ID3D11Texture2D* staging;
    std::string file; // empty: not used yet
};
static struct // render thread
{
    ULONGLONG nextPoll;
    unsigned frames;  // wanted, 0: not capturing
    unsigned eyes;    // slices wanted (1: the left eye only, for more frames in the same memory)
    unsigned taken;   // slice 0's so far
    bool ready;       // the staging textures are made
    unsigned settle;  // frames still to let pass
    std::vector<Taken> images; // made on the first frame, which is not taken: making them takes longer than a frame
    size_t used;
    std::string meta; // one JSON object per line
    std::wstring dir;
} g_cap;

static std::wstring NextToPlugin(const wchar_t* extension)
{
    std::wstring path = g_logPath; // <plugins>\<name>.log
    return path.substr(0, path.rfind(L'.')) + extension;
}

bool CaptureActive()
{
    if (g_cap.frames)
        return true;
    ULONGLONG now = GetTickCount64();
    if (now < g_cap.nextPoll)
        return false;
    g_cap.nextPoll = now + 250;
    static const std::wstring trigger = NextToPlugin(L".capture");
    if (GetFileAttributesW(trigger.c_str()) == INVALID_FILE_ATTRIBUTES)
        return false;
    unsigned frames = 32, eyes = 2;
    if (FILE* f = _wfsopen(trigger.c_str(), L"r", _SH_DENYNO))
    {
        char text[64] {};
        fread(text, 1, sizeof text - 1, f);
        fclose(f);
        sscanf_s(text, "frames=%u eyes=%u", &frames, &eyes);
    }
    DeleteFileW(trigger.c_str());
    g_cap.frames = std::clamp(frames, 1u, 240u), g_cap.taken = 0, g_cap.eyes = eyes;
    g_cap.dir = NextToPlugin(L"_capture");
    CreateDirectoryW(g_cap.dir.c_str(), nullptr);
    Log("capture: %u frame(s) of the upscaler's inputs and output", g_cap.frames);
    return true;
}

static unsigned PixelBytes(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
        return 16;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return 8;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
        return 2;
    default:
        return 4;
    }
}

static void WriteAll(ID3D11DeviceContext* ctx)
{
    unsigned failed = 0;
    size_t written = 0;
    for (Taken& t : g_cap.images)
    {
        if (t.file.empty())
        {
            t.staging->Release();
            continue;
        }
        written++;
        D3D11_TEXTURE2D_DESC d;
        t.staging->GetDesc(&d);
        D3D11_MAPPED_SUBRESOURCE map;
        std::wstring path = g_cap.dir + L"\\" + std::wstring(t.file.begin(), t.file.end());
        FILE* f = nullptr;
        if (SUCCEEDED(ctx->Map(t.staging, 0, D3D11_MAP_READ, 0, &map)))
        {
            if ((f = _wfsopen(path.c_str(), L"wb", _SH_DENYWR)) != nullptr)
                for (UINT y = 0; y < d.Height; y++)
                    fwrite(static_cast<const uint8_t*>(map.pData) + size_t { y } * map.RowPitch, PixelBytes(d.Format),
                           d.Width, f);
            ctx->Unmap(t.staging, 0);
        }
        f ? fclose(f) : ++failed;
        t.staging->Release();
    }
    if (FILE* f = _wfsopen((g_cap.dir + L"\\frames.jsonl").c_str(), L"wb", _SH_DENYWR))
        fwrite(g_cap.meta.data(), 1, g_cap.meta.size(), f), fclose(f); // last: a reader waits for it
    Log("capture: %zu image(s) written, %u failed", written, failed);
    g_cap.images.clear(), g_cap.meta.clear(), g_cap.used = 0, g_cap.ready = false, g_cap.frames = 0;
}

static void Append(const char* fmt, ...)
{
    char text[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof text, fmt, args);
    va_end(args);
    g_cap.meta += text;
}

static void AppendFloats(const char* name, const float* v, unsigned n)
{
    Append(",\"%s\":[", name);
    for (unsigned i = 0; i < n; i++)
        Append(i ? ",%.9g" : "%.9g", v[i]);
    g_cap.meta += "]";
}

// The first frame's textures say what the others will need: one staging texture each, touched once by a copy (the first
// use is slow too).
static void Prepare(ID3D11DeviceContext* ctx, unsigned slice, unsigned slices, std::initializer_list<CaptureImage> images)
{
    static std::vector<ID3D11Texture2D*> sources; // render thread
    if (slice == 0)
        sources.clear();
    for (const CaptureImage& image : images)
        if (image.texture)
            sources.push_back(image.texture);
    if (slice + 1 != slices)
        return;
    ID3D11Device* device = nullptr;
    ctx->GetDevice(&device);
    bool ok = true;
    for (unsigned n = 0; ok && n < g_cap.frames; n++)
        for (ID3D11Texture2D* source : sources)
        {
            D3D11_TEXTURE2D_DESC d;
            source->GetDesc(&d);
            d.Usage = D3D11_USAGE_STAGING, d.BindFlags = 0, d.MiscFlags = 0, d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ID3D11Texture2D* staging = nullptr;
            if (!(ok = SUCCEEDED(device->CreateTexture2D(&d, nullptr, &staging))))
                break;
            ctx->CopyResource(staging, source);
            g_cap.images.push_back({ staging, {} });
        }
    device->Release();
    g_cap.ready = true, g_cap.settle = 45;
    if (!ok)
        Log("capture: only %zu images fit in memory", g_cap.images.size());
}

void CaptureFrame(ID3D11DeviceContext* ctx, const Frame& f, unsigned slice, unsigned slices,
                  std::initializer_list<CaptureImage> images, const ObjectMotion* motion)
{
    slices = (std::min)(slices, (std::max)(g_cap.eyes, 1u));
    if (slice >= slices)
        return;
    if (!g_cap.ready)
        return Prepare(ctx, slice, slices, images);
    if (g_cap.settle)
    { // making them stalled the game: let the upscaler's history and the frame rate settle first
        g_cap.settle -= slice + 1 == slices;
        return;
    }
    LARGE_INTEGER now, freq;
    QueryPerformanceCounter(&now), QueryPerformanceFrequency(&freq);
    Append("{\"frame\":%u,\"slice\":%u,\"ms\":%.3f,\"in\":[%u,%u],\"out\":[%u,%u],\"reset\":%d", g_cap.taken, slice,
           static_cast<double>(now.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart), f.init.inW, f.init.inH,
           f.init.outW, f.init.outH, f.exec.reset);
    float jitter[2] = { f.exec.jitterX, f.exec.jitterY }, scale[2] = { f.exec.mvScaleX, f.exec.mvScaleY };
    AppendFloats("jitter", jitter, 2), AppendFloats("mvScale", scale, 2);
    Append(",\"images\":{");
    bool first = true;
    for (const CaptureImage& image : images)
    {
        if (!image.texture)
            continue;
        D3D11_TEXTURE2D_DESC d;
        image.texture->GetDesc(&d);
        size_t at = g_cap.used++;
        D3D11_TEXTURE2D_DESC have {};
        if (at < g_cap.images.size())
            g_cap.images[at].staging->GetDesc(&have);
        if (at >= g_cap.images.size() || have.Width != d.Width || have.Height != d.Height || have.Format != d.Format)
            continue; // resized since: left out
        ctx->CopyResource(g_cap.images[at].staging, image.texture);
        char file[64];
        snprintf(file, sizeof file, "%04u_%u_%s.bin", g_cap.taken, slice, image.name);
        g_cap.images[at].file = file;
        Append("%s\"%s\":{\"file\":\"%s\",\"size\":[%u,%u],\"format\":%d}", first ? "" : ",", image.name, file, d.Width,
               d.Height, d.Format);
        first = false;
    }
    g_cap.meta += "}";
    if (motion && slice < motion->views)
    { // the moving objects, as objmotion.hlsl gets them
        AppendFloats("p0", motion->p0[slice], 4), AppendFloats("p1", motion->p1[slice], 4);
        AppendFloats("q", motion->q[slice], 12);
        AppendFloats("objects", motion->rows[slice][0], motion->count * kMoverRows * 4);
    }
    g_cap.meta += "}\n";
    if (slice + 1 == slices && ++g_cap.taken >= g_cap.frames)
        WriteAll(ctx);
}
