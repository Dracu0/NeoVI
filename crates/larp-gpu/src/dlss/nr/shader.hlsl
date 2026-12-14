// DLSS 5 neural rendering's own passes (`crate::dlss::nr`), compiled on demand
// like the sharpener's (`cs_5_1`).
//
// The model is shown an 8-bit, display-encoded picture at its working size:
// the "proxy". The encode pass makes it from the title's picture: an SDR
// picture as it is (or smaller), an HDR10 picture (PQ, BT.2020) brought to
// linear BT.709 relative to the paper white and pressed into [0, 1) by one
// hue-keeping scalar (x / sqrt(x^2 + 1) on the peak channel: midtones stay
// nearly as they are, the paper white lands at 0.71, nothing clips).
//
// The resolve pass lays the model's answer on the title's picture at its
// own size, per channel, in linear light:
//
//     result = (original + K) * (given + K) / (shown + K) - K
//
// with `shown` what the model was shown and `given` what it gave (both
// enlarged where it worked smaller). Where the picture is what the model
// was shown, that is the model's own answer; where the picture is finer
// (the model worked smaller) or brighter (an HDR highlight the proxy
// pressed down), the model's change is carried over as a ratio, which an
// 8-bit step of the proxy cannot blow up. Near black it is the change
// itself.

cbuffer Params : register(b0) {
    uint g_mode;       // 0 encode, 1 resolve
    uint g_hdr;        // the picture is HDR10: PQ over BT.2020
    uint g_src_srgb;   // the picture's view decodes sRGB itself
    uint g_same_size;  // the model works at the picture's size
    uint g_src_w;
    uint g_src_h;
    uint g_work_w;
    uint g_work_h;
    float g_white;     // HDR10: the nits that are 1.0 (paper white)
    float g_max_ratio; // HDR10: the most a pixel's light is raised
    float g_pad0;
    float g_pad1;
};

Texture2D<float4> g_src : register(t0);   // the title's picture
Texture2D<float4> g_proxy : register(t1); // resolve: what the model was shown
Texture2D<float4> g_model : register(t2); // resolve: what the model gave
RWTexture2D<float4> g_dst : register(u0); // encode: the proxy. resolve: the picture
SamplerState g_linear : register(s0);

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// Where the resolve goes from a change (below) to a ratio (above), in
// linear light with white (SDR) or the paper white (HDR10) at 1.
static const float K = 0.05;

float3 finite_or_zero(float3 v) {
    return float3(isfinite(v.x) ? v.x : 0.0, isfinite(v.y) ? v.y : 0.0, isfinite(v.z) ? v.z : 0.0);
}

float3 srgb_to_linear(float3 v) {
    v = saturate(v);
    return lerp(v / 12.92, pow((v + 0.055) / 1.055, 2.4), step(0.04045, v));
}

float3 linear_to_srgb(float3 v) {
    v = saturate(v);
    return lerp(v * 12.92, 1.055 * pow(max(v, 1e-8), 1.0 / 2.4) - 0.055, step(0.0031308, v));
}

// SMPTE ST 2084.
static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;

float3 pq_to_nits(float3 e) {
    float3 p = pow(saturate(e), 1.0 / PQ_M2);
    return 10000.0 * pow(max(p - PQ_C1, 0.0) / max(PQ_C2 - PQ_C3 * p, 1e-6), 1.0 / PQ_M1);
}

float3 nits_to_pq(float3 nits) {
    float3 y = pow(saturate(nits / 10000.0), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y), PQ_M2);
}

float3 bt2020_to_bt709(float3 c) {
    return float3(
        dot(c, float3(1.6604910, -0.5876411, -0.0728499)),
        dot(c, float3(-0.1245505, 1.1328999, -0.0083494)),
        dot(c, float3(-0.0181508, -0.1005789, 1.1187297)));
}

float3 bt709_to_bt2020(float3 c) {
    return float3(
        dot(c, float3(0.6274040, 0.3292820, 0.0433136)),
        dot(c, float3(0.0690970, 0.9195400, 0.0113612)),
        dot(c, float3(0.0163916, 0.0880132, 0.8955950)));
}

// The picture's value as linear light: SDR in [0, 1], HDR10 in BT.709
// with the paper white at 1 (below zero outside BT.709).
float3 decode(float3 c) {
#if NR_HDR
    return finite_or_zero(bt2020_to_bt709(pq_to_nits(c)) / max(g_white, 1.0));
#elif NR_SRC_SRGB
    return saturate(c);
#else
    return srgb_to_linear(c);
#endif
}

// The inverse of `decode`, in what the picture stores.
float3 encode(float3 lin) {
#if NR_HDR
    return nits_to_pq(max(bt709_to_bt2020(lin), 0.0) * max(g_white, 1.0));
#else
    return linear_to_srgb(lin);
#endif
}

// Linear light into the proxy's range: one scalar on the peak channel, so
// no hue moves and no channel clips.
float3 to_proxy(float3 lin) {
    lin = max(lin, 0.0);
#if NR_HDR
    float m = max(lin.r, max(lin.g, lin.b));
    return m > 1e-6 ? lin * rsqrt(m * m + 1.0) : lin;
#else
    return saturate(lin);
#endif
}

#if NR_MODE == 0
#if NR_ENCODE_MODE == 2
// Worst case when `g_src * 8 <= g_work * 11` (up to span = 1.375, covering
// 75% scale and tiny clamped windows): 2 + floor((8*S - 2) / W) <= 12.
// 12 * 12 * 12 bytes = 1,728 bytes of LDS per threadgroup.
groupshared float3 g_enc_tile[12][12];
#endif

void encode_pass(uint2 tid, uint2 gid, uint gidx) {
#if NR_ENCODE_MODE == 0
    if (tid.x >= g_work_w || tid.y >= g_work_h) {
        return;
    }
    float3 p = to_proxy(decode(g_src.Load(int3((int2)tid, 0)).rgb));
    g_dst[tid] = float4(linear_to_srgb(p), 1.0);
#elif NR_ENCODE_MODE == 1
    if (tid.x >= g_work_w || tid.y >= g_work_h) {
        return;
    }
    // Exact 2x2 box downsample: all four weights are 1.0 and sum to 4.0.
    int2 p = (int2)(tid * 2u);
    float3 sum = to_proxy(decode(g_src.Load(int3(p, 0)).rgb))
        + to_proxy(decode(g_src.Load(int3(p + int2(1, 0), 0)).rgb))
        + to_proxy(decode(g_src.Load(int3(p + int2(0, 1), 0)).rgb))
        + to_proxy(decode(g_src.Load(int3(p + int2(1, 1), 0)).rgb));
    g_dst[tid] = float4(linear_to_srgb(sum * 0.25), 1.0);
#elif NR_ENCODE_MODE == 2
    // Exact rational footprint bounds for the 8x8 output group: avoids FP32
    // overshoot (e.g. float(4)/float(3) = 0x3faaaaab) pushing gx = 3k+2 to a
    // bogus 12th tap or reading outside the 12x12 tile.
    uint2 work = uint2(g_work_w, g_work_h);
    uint2 src = uint2(g_src_w, g_src_h);
    uint2 base = gid * 8u;
    uint2 tile_end = min(base + 8u, work);
    uint2 tile_i0 = (base * src) / work;
    uint2 tile_i1 = (tile_end * src - 1u) / work;
    uint2 tile_size = tile_i1 - tile_i0 + uint2(1u, 1u);
    uint tile_count = tile_size.x * tile_size.y;
    for (uint i = gidx; i < tile_count; i += 64u) {
        uint ly = i / tile_size.x;
        uint lx = i - ly * tile_size.x;
        uint2 src_at = tile_i0 + uint2(lx, ly);
        g_enc_tile[ly][lx] = to_proxy(decode(g_src.Load(int3((int2)src_at, 0)).rgb));
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid.x >= g_work_w || tid.y >= g_work_h) {
        return;
    }
    uint2 a = tid * src;
    uint2 b = (tid + 1u) * src;
    uint2 i0 = a / work;
    uint2 i1 = (b - 1u) / work;
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint y = i0.y; y <= i1.y; ++y) {
        uint lo_y = max(a.y, y * work.y);
        uint hi_y = min(b.y, (y + 1u) * work.y);
        float wy = (float)(hi_y - lo_y);
        float3 row = float3(0.0, 0.0, 0.0);
        for (uint x = i0.x; x <= i1.x; ++x) {
            uint lo_x = max(a.x, x * work.x);
            uint hi_x = min(b.x, (x + 1u) * work.x);
            float wx = (float)(hi_x - lo_x);
            row += g_enc_tile[y - tile_i0.y][x - tile_i0.x] * wx;
        }
        sum += row * wy;
    }
    g_dst[tid] = float4(linear_to_srgb(sum / ((float)src.x * (float)src.y)), 1.0);
#else
    if (tid.x >= g_work_w || tid.y >= g_work_h) {
        return;
    }
    // Untiled exact rational area-weighted box downsample for ratios steeper
    // than 11/8 (e.g. non-exact 50% such as 1366 -> 682, which spans > 12 px).
    uint2 work = uint2(g_work_w, g_work_h);
    uint2 src = uint2(g_src_w, g_src_h);
    uint2 a = tid * src;
    uint2 b = (tid + 1u) * src;
    uint2 i0 = a / work;
    uint2 i1 = (b - 1u) / work;
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint y = i0.y; y <= i1.y; ++y) {
        uint lo_y = max(a.y, y * work.y);
        uint hi_y = min(b.y, (y + 1u) * work.y);
        float wy = (float)(hi_y - lo_y);
        float3 row = float3(0.0, 0.0, 0.0);
        for (uint x = i0.x; x <= i1.x; ++x) {
            uint lo_x = max(a.x, x * work.x);
            uint hi_x = min(b.x, (x + 1u) * work.x);
            float wx = (float)(hi_x - lo_x);
            row += to_proxy(decode(g_src.Load(int3((int)x, (int)y, 0)).rgb)) * wx;
        }
        sum += row * wy;
    }
    g_dst[tid] = float4(linear_to_srgb(sum / ((float)src.x * (float)src.y)), 1.0);
#endif
}
#else
#if !NR_SAME_SIZE
// Worst case across all `g_work <= g_src` (including tiny clamped windows
// 65..=74 px where `g_work = 64` makes `scale > 6/7`) is a 9x9 tile:
// 2 * 81 * 12 bytes = 1,944 bytes of LDS per threadgroup.
groupshared float3 g_tile_proxy[9][9];
groupshared float3 g_tile_model[9][9];

// Exact rational equivalent of `clamp((t + 0.5) * work / src - 0.5, 0, work - 1)`:
// keeps tile spans bounded to <= 9 texels without FP32 rounding drift and
// avoids loading a second texel when the blend weight is exactly zero.
void proxy_coord(uint t, uint work, uint src, out uint p0, out uint p1, out float f) {
    uint lhs = (2u * t + 1u) * work;
    uint den = 2u * src;
    if (lhs <= src) {
        p0 = 0u;
        p1 = 0u;
        f = 0.0;
        return;
    }
    uint num = lhs - src;
    uint max_p = work - 1u;
    if (num >= max_p * den) {
        p0 = max_p;
        p1 = max_p;
        f = 0.0;
        return;
    }
    p0 = num / den;
    uint rem = num - p0 * den;
    p1 = rem != 0u ? (p0 + 1u) : p0;
    f = (float)rem / (float)den;
}
#endif

// `PROXY_FORMAT` is `DXGI_FORMAT_R8G8B8A8_UNORM` holding sRGB values, so
// hardware bilinear filtering would average in gamma space and darken thin
// foliage and waterline edges. Decode each tap to linear before blending.
void resolve_pass(uint2 tid, uint2 gid, uint gidx) {
#if !NR_SAME_SIZE
    uint2 base = gid * 8u;
    uint2 last = min(base + 7u, uint2(g_src_w - 1u, g_src_h - 1u));
    uint tile_p0x, tile_p0y, tile_p1x, tile_p1y;
    uint unused_u;
    float unused_f;
    proxy_coord(base.x, g_work_w, g_src_w, tile_p0x, unused_u, unused_f);
    proxy_coord(base.y, g_work_h, g_src_h, tile_p0y, unused_u, unused_f);
    proxy_coord(last.x, g_work_w, g_src_w, unused_u, tile_p1x, unused_f);
    proxy_coord(last.y, g_work_h, g_src_h, unused_u, tile_p1y, unused_f);
    uint2 tile_p0 = uint2(tile_p0x, tile_p0y);
    uint2 tile_p1 = uint2(tile_p1x, tile_p1y);
    uint2 tile_size = tile_p1 - tile_p0 + uint2(1u, 1u);
    uint tile_count = tile_size.x * tile_size.y;
    for (uint i = gidx; i < tile_count; i += 64u) {
        uint ly = i / tile_size.x;
        uint lx = i - ly * tile_size.x;
        int3 src_at = int3((int2)(tile_p0 + uint2(lx, ly)), 0);
        g_tile_proxy[ly][lx] = srgb_to_linear(g_proxy.Load(src_at).rgb);
        g_tile_model[ly][lx] = srgb_to_linear(g_model.Load(src_at).rgb);
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    if (tid.x >= g_src_w || tid.y >= g_src_h) {
        return;
    }
    float4 source = g_src.Load(int3((int2)tid, 0));
    float3 original = decode(source.rgb);
    float3 shown_lin;
    float3 given_lin;
#if NR_SAME_SIZE
    shown_lin = srgb_to_linear(g_proxy.Load(int3((int2)tid, 0)).rgb);
    given_lin = srgb_to_linear(g_model.Load(int3((int2)tid, 0)).rgb);
#else
    uint p0x, p1x, p0y, p1y;
    float fx, fy;
    proxy_coord(tid.x, g_work_w, g_src_w, p0x, p1x, fx);
    proxy_coord(tid.y, g_work_h, g_src_h, p0y, p1y, fy);
    uint lx0 = p0x - tile_p0.x;
    uint lx1 = p1x - tile_p0.x;
    uint ly0 = p0y - tile_p0.y;
    uint ly1 = p1y - tile_p0.y;
    shown_lin = lerp(
        lerp(g_tile_proxy[ly0][lx0], g_tile_proxy[ly0][lx1], fx),
        lerp(g_tile_proxy[ly1][lx0], g_tile_proxy[ly1][lx1], fx),
        fy);
    given_lin = lerp(
        lerp(g_tile_model[ly0][lx0], g_tile_model[ly0][lx1], fx),
        lerp(g_tile_model[ly1][lx0], g_tile_model[ly1][lx1], fx),
        fy);
#endif
    float3 before = max(original, 0.0);
    float3 result =
        (before + K) * (given_lin + K) / (shown_lin + K) - K;
#if NR_HDR
    // Brightening is held to `g_max_ratio` of the pixel's light (plus
    // a floor): a highlight in a part the model brightened as a whole.
    float was = dot(before, LUMA);
    float now = dot(max(result, 0.0), LUMA);
    float most = was * g_max_ratio + 0.02;
    if (now > most) {
        result *= most / now;
    }
#endif
    // Colour outside BT.709, which the proxy cannot hold, is kept as it was.
    result += min(original, 0.0);
    g_dst[tid] = float4(encode(finite_or_zero(result)), source.a);
}
#endif

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
#if NR_MODE == 0
    encode_pass(tid.xy, gid.xy, gidx);
#else
    resolve_pass(tid.xy, gid.xy, gidx);
#endif
}
