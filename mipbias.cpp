// mipbias.cpp: texture mip bias while the bridge upscales (Beat Saber in VR, URP TAA without post-processing).
// Rendered smaller, every texture picks mips for the smaller size and the upscaled image comes out soft; with a bias of
// log2(render scale) they pick the mips the output size would. The game's own shaders do not read URP's global mip
// bias, so each mipmapped Texture2D gets it on its sampler (Texture.mipMapBias), and its own value back when upscaling
// stops. How it works: docs/DESIGN.md, "Texture mip bias while upscaling (Beat Saber)".
#include "bridge.h"
#include <cmath>
#include <unordered_map>

static struct
{
    Managed getType, findAll, getBias, setBias, mipCount;
    void* textureType; // System.Type of UnityEngine.Texture2D (kept alive by a GC handle)
    size_t cachedPtr;  // UnityEngine.Object.m_CachedPtr
    void* origLoaded;
    bool installed;
    // main thread
    float applied;       // the bias added now (0: none)
    bool scanned;        // the loaded textures have been looked at with the current bias
    ULONGLONG rescanAt;  // a scene loaded: look again then (Addressables finish loading after the scene)
} g_mb;

struct Biased
{
    float original;
    uintptr_t handle; // keeps the managed texture (and so this pointer) alive
};
static std::unordered_map<void*, Biased> g_textures; // main thread

static bool Live(void* object)
{
    return object && *reinterpret_cast<void**>(static_cast<uint8_t*>(object) + g_mb.cachedPtr) != nullptr;
}

// SceneManager.Internal_SceneLoaded: new textures to bias, now and once their Addressables have loaded.
static void PreSceneLoaded(void*, void*, void*, void*) { g_mb.rescanAt = GetTickCount64() + 3000, g_mb.scanned = false; }

// Every loaded Texture2D with mips not yet known, at the current bias. Main thread.
static unsigned Scan(float bias)
{
    auto* all = CallManaged<uint8_t*>(g_mb.findAll, g_mb.textureType);
    size_t n = all ? *reinterpret_cast<uintptr_t*>(all + kArrayLength) : 0;
    unsigned added = 0;
    for (size_t i = 0; i < n; i++)
    {
        void* texture = reinterpret_cast<void**>(all + kArrayData)[i];
        if (!Live(texture) || g_textures.count(texture) || CallManaged<int>(g_mb.mipCount, texture) <= 1)
            continue;
        float original = CallManaged<float>(g_mb.getBias, texture);
        uintptr_t handle = il2cpp.gchandleNew(texture, false);
        if (!handle)
            continue;
        g_textures[texture] = { original, handle };
        CallManaged<void>(g_mb.setBias, texture, original + bias);
        added++;
    }
    return added;
}

void MipBiasUpdate(float bias)
{
    if (!g_mb.installed)
        return;
    bias = std::isfinite(bias) ? std::clamp(bias, -3.0f, 0.0f) : 0.0f;
    if (std::fabs(bias - g_mb.applied) > 0.001f)
    { // a new value for every known texture; gone ones dropped
        for (auto it = g_textures.begin(); it != g_textures.end();)
        {
            if (Live(it->first))
            {
                CallManaged<void>(g_mb.setBias, it->first, it->second.original + bias);
                ++it;
                continue;
            }
            il2cpp.gchandleFree(it->second.handle);
            it = g_textures.erase(it);
        }
        Log("texture mip bias: %.2f on %zu texture(s)%s", bias, g_textures.size(),
            bias == 0.0f ? " (their own values back)" : "");
        g_mb.applied = bias, g_mb.scanned = false;
        if (bias == 0.0f)
        { // nothing to keep track of until upscaling comes back
            for (auto& [texture, b] : g_textures)
                il2cpp.gchandleFree(b.handle);
            g_textures.clear();
        }
    }
    if (bias == 0.0f)
        return;
    ULONGLONG now = GetTickCount64();
    bool due = g_mb.rescanAt && now >= g_mb.rescanAt;
    if (g_mb.scanned && !due)
        return;
    if (due)
        g_mb.rescanAt = 0; // a scene load: looked at once right away, once more 3 s later
    g_mb.scanned = true;
    if (unsigned added = Scan(bias))
        Log("texture mip bias: %.2f on %u more texture(s), %zu in all", bias, added, g_textures.size());
}

void InstallMipBias()
{
    bool ok = il2cpp.stringNew && il2cpp.gchandleNew && il2cpp.gchandleFree;
    g_mb.cachedPtr = FieldOffset(FindClass("UnityEngine", "Object"), "m_CachedPtr", false, ok);
    g_mb.getType = FindManaged("System", "Type", "GetType", 1, nullptr);
    g_mb.findAll = FindManaged("UnityEngine", "Resources", "FindObjectsOfTypeAll", 1, nullptr);
    g_mb.getBias = FindManaged("UnityEngine", "Texture", "get_mipMapBias", 0, nullptr);
    g_mb.setBias = FindManaged("UnityEngine", "Texture", "set_mipMapBias", 1, nullptr);
    g_mb.mipCount = FindManaged("UnityEngine", "Texture", "get_mipmapCount", 0, nullptr);
    for (const Managed* m : { &g_mb.getType, &g_mb.findAll, &g_mb.getBias, &g_mb.setBias, &g_mb.mipCount })
        ok = ok && m->found();
    void* scenes = FindClass("UnityEngine.SceneManagement", "SceneManager");
    const MethodInfo* loaded = scenes ? il2cpp.methodFromName(scenes, "Internal_SceneLoaded", 2) : nullptr;
    if (ok && loaded && !IsStub(loaded))
        PreHook(loaded, &PreSceneLoaded, &g_mb.origLoaded);
    g_mb.installed = ok;
    Log("texture mip bias while upscaling: %s%s", ok ? "available" : "unavailable",
        ok && !g_mb.origLoaded ? " (scene loads not seen: textures loaded later keep their bias)" : "");
}

// Main thread, first use: the System.Type the texture search takes (Type.GetType runs managed code, so not on the
// install thread).
bool MipBiasReady()
{
    if (!g_mb.installed || g_mb.textureType)
        return g_mb.textureType != nullptr;
    void* name = il2cpp.stringNew("UnityEngine.Texture2D, UnityEngine.CoreModule");
    void* type = name ? CallManaged<void*>(g_mb.getType, name) : nullptr;
    if (!type || !il2cpp.gchandleNew(type, false))
    {
        g_mb.installed = false;
        Log("texture mip bias: UnityEngine.Texture2D's type not found, off");
        return false;
    }
    g_mb.textureType = type;
    return true;
}
