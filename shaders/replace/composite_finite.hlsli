#ifndef LARP_COMPOSITE_FINITE_INCLUDED
#define LARP_COMPOSITE_FINITE_INCLUDED

bool composite_is_finite(float v)
{
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

float clamp_bloom_channel(float v)
{
    return composite_is_finite(v) ? clamp(v, 0.0f, 65504.0f) : 0.0f;
}

float3 clamp_bloom(float3 v)
{
    return float3(clamp_bloom_channel(v.x), clamp_bloom_channel(v.y), clamp_bloom_channel(v.z));
}

float finite_or_zero(float v)
{
    return composite_is_finite(v) ? v : 0.0f;
}

float safe_log2(float x)
{
    if (x > 0.0f && composite_is_finite(x)) {
        float r = log2(x);
        if (composite_is_finite(r)) return r;
    }
    return -126.0f;
}

#endif
