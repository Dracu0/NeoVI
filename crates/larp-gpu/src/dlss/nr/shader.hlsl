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
    if (g_hdr != 0) {
        return finite_or_zero(bt2020_to_bt709(pq_to_nits(c)) / max(g_white, 1.0));
    }
    return g_src_srgb != 0 ? saturate(c) : srgb_to_linear(c);
}

// The inverse of `decode`, in what the picture stores.
float3 encode(float3 lin) {
    if (g_hdr != 0) {
        return nits_to_pq(max(bt709_to_bt2020(lin), 0.0) * max(g_white, 1.0));
    }
    return linear_to_srgb(lin);
}

// Linear light into the proxy's range: one scalar on the peak channel, so
// no hue moves and no channel clips.
float3 to_proxy(float3 lin) {
    lin = max(lin, 0.0);
    if (g_hdr == 0) {
        return saturate(lin);
    }
    float m = max(lin.r, max(lin.g, lin.b));
    return m > 1e-6 ? lin * rsqrt(m * m + 1.0) : lin;
}

float4 load_src(int2 at) {
    int2 q = clamp(at, int2(0, 0), int2((int)g_src_w - 1, (int)g_src_h - 1));
    return g_src.Load(int3(q, 0));
}

void encode_pass(uint2 tid) {
    if (tid.x >= g_work_w || tid.y >= g_work_h) {
        return;
    }
    if (g_same_size != 0) {
        float3 p = to_proxy(decode(load_src(int2(tid)).rgb));
        g_dst[tid] = float4(linear_to_srgb(p), 1.0);
        return;
    }
    // Area-weighted box downsample over the output pixel's footprint in the
    // picture, accumulated in linear light before re-encoding to sRGB so
    // non-integer ratios (such as 75%) never skip or double-snap pixels.
    float2 span = float2((float)g_src_w / (float)g_work_w, (float)g_src_h / (float)g_work_h);
    float2 p0 = float2(tid) * span;
    float2 p1 = float2(tid + 1u) * span;
    int2 max_coord = int2((int)g_src_w - 1, (int)g_src_h - 1);
    int2 i0 = clamp((int2)floor(p0), int2(0, 0), max_coord);
    int2 i1 = clamp((int2)ceil(p1) - 1, i0, max_coord);
    float3 sum = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    for (int y = i0.y; y <= i1.y; ++y) {
        float wy = max(0.0, min(p1.y, (float)(y + 1)) - max(p0.y, (float)y));
        for (int x = i0.x; x <= i1.x; ++x) {
            float wx = max(0.0, min(p1.x, (float)(x + 1)) - max(p0.x, (float)x));
            float w = wx * wy;
            if (w > 0.0) {
                sum += to_proxy(decode(load_src(int2(x, y)).rgb)) * w;
                wsum += w;
            }
        }
    }
    g_dst[tid] = float4(linear_to_srgb(sum / max(wsum, 1e-6)), 1.0);
}

// `PROXY_FORMAT` is `DXGI_FORMAT_R8G8B8A8_UNORM` holding sRGB values, so
// hardware bilinear filtering would average in gamma space and darken thin
// foliage and waterline edges. Decode each tap to linear before blending.
float3 sample_proxy_linear(Texture2D<float4> tex, uint2 tid) {
    float2 scale = float2((float)g_work_w / (float)g_src_w, (float)g_work_h / (float)g_src_h);
    float2 max_pos = float2((float)(g_work_w - 1u), (float)(g_work_h - 1u));
    float2 pos = clamp((float2(tid) + 0.5) * scale - 0.5, float2(0.0, 0.0), max_pos);
    int2 max_coord = int2((int)g_work_w - 1, (int)g_work_h - 1);
    int2 p0 = (int2)floor(pos);
    int2 p1 = min(p0 + int2(1, 1), max_coord);
    float2 f = pos - float2(p0);
    float3 c00 = srgb_to_linear(tex.Load(int3(p0, 0)).rgb);
    float3 c10 = srgb_to_linear(tex.Load(int3(p1.x, p0.y, 0)).rgb);
    float3 c01 = srgb_to_linear(tex.Load(int3(p0.x, p1.y, 0)).rgb);
    float3 c11 = srgb_to_linear(tex.Load(int3(p1, 0)).rgb);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

void resolve_pass(uint2 tid) {
    if (tid.x >= g_src_w || tid.y >= g_src_h) {
        return;
    }
    float4 source = g_src.Load(int3(tid, 0));
    float3 original = decode(source.rgb);
    float3 shown_lin;
    float3 given_lin;
    if (g_same_size != 0) {
        shown_lin = srgb_to_linear(g_proxy.Load(int3(tid, 0)).rgb);
        given_lin = srgb_to_linear(g_model.Load(int3(tid, 0)).rgb);
    } else {
        shown_lin = sample_proxy_linear(g_proxy, tid);
        given_lin = sample_proxy_linear(g_model, tid);
    }
    float3 before = max(original, 0.0);
    float3 result =
        (before + K) * (given_lin + K) / (shown_lin + K) - K;
    if (g_hdr != 0) {
        // Brightening is held to `g_max_ratio` of the pixel's light (plus
        // a floor): a highlight in a part the model brightened as a whole.
        float was = dot(before, LUMA);
        float now = dot(max(result, 0.0), LUMA);
        float most = was * g_max_ratio + 0.02;
        if (now > most) {
            result *= most / now;
        }
    }
    // Colour outside BT.709, which the proxy cannot hold, is kept as it was.
    result += min(original, 0.0);
    g_dst[tid] = float4(encode(finite_or_zero(result)), source.a);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (g_mode == 0) {
        encode_pass(tid.xy);
    } else {
        resolve_pass(tid.xy);
    }
}
