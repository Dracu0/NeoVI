// Sun ray cutouts. Read the same 116-byte records and packed UV data as the
// first material test in trace_shadow_rays.hlsli. Only used on the original
// untextured class-3 accept path. Missing resources retain the original hit.
// Adapted from GimzzyLarp 60bd1c1187 (GPL-3.0-or-later).
#ifndef LEAF_ALPHA_HLSLI
#define LEAF_ALPHA_HLSLI
uint leafWord(uint slot, uint offset)
{
    uint bias = view_shifts.Load<uint>(slot * 4u);
    uint pos = bias + offset;
    return heap_ByteAddressBuffer(NonUniformResourceIndex(slot)).Load<uint>(min(pos < bias ? offset : pos, 0x7fffffc0u) & ~3u);
}

uint leafCorner(uint indices, uint pos)
{
    uint word = leafWord(indices, pos);
    return (word >> ((pos & 2u) * 8u)) & 0xffffu;
}

float2 leafUV(uint vertices, uint header, uint corner)
{
    uint offset = ((header >> 7u) & 0x01fffffcu) + corner * ((header >> 3u) & 60u);
    uint a = leafWord(vertices, offset);
    if ((header & 15u) == 2u)
        return asfloat(uint2(a, leafWord(vertices, offset + 4u)));
    int2 packed = int2(asint(a << 16) >> 16, asint(a) >> 16);
    return max(float2(packed) / 32767.0f, -1.0f) * asfloat(leafWord(vertices, 124u));
}

bool leafAccept(uint records, uint addr, uint prim, float2 bary, SamplerState samp)
{
    ByteAddressBuffer rec = heap_ByteAddressBuffer(records);
    float cutoff = asfloat(rec.Load<uint>(addr + 84u));
    if (!(cutoff > 0.0f && cutoff <= 1.0f))
        return true;
    uint flags = rec.Load<uint>(addr);
    if ((flags & 0x3c000u) != 0u)
        return true;
    uint indices = rec.Load<uint>(addr + 12u) & 0x07ffffffu;
    uint vertices = rec.Load<uint>(addr + 16u) & 0x07ffffffu;
    uint tex = rec.Load<uint>(addr + 52u) & 0x07ffffffu;
    if (min(indices, min(vertices, tex)) == 0u || max(indices, max(vertices, tex)) > 606782u)
        return true;
    uint triStart = ((leafWord(indices, 0u) << 4u) & 0x1ffff0u) | 12u;
    uint triCount = leafWord(indices, 4u);
    if (prim >= triCount)
        return true;
    uint packedTri = leafWord(indices, triStart + prim * 4u);
    uint cluster = 12u + ((packedTri >> 17u) & 0x7ff0u);
    uint listOffset = ((leafWord(indices, cluster) << 2u) & 65536u)
                    | (leafWord(indices, cluster + 4u) & 0xffffu);
    uint base = triStart + triCount * 4u + listOffset * 2u;
    uint i0 = leafCorner(indices, base + ((packedTri << 1u) & 254u));
    uint i1 = leafCorner(indices, base + ((packedTri >> 6u) & 254u));
    uint i2 = leafCorner(indices, base + ((packedTri >> 13u) & 254u));
    bool flip = (rec.Load<uint>(addr + 4u) & 64u) != 0u;
    uint header = leafWord(vertices, 12u);
    if (((header >> 3u) & 60u) == 0u)
        return true;
    float2 uv = (1.0f - bary.x - bary.y) * leafUV(vertices, header, flip ? i2 : i0)
              + bary.x * leafUV(vertices, header, i1)
              + bary.y * leafUV(vertices, header, flip ? i0 : i2);
    float4 st = asfloat(rec.Load4(addr + 68u));
    uv = uv * st.xy + st.zw;
    if (!all(isfinite(uv)))
        return true;
    return heap_Texture2D_float4(NonUniformResourceIndex(tex)).SampleLevel(samp, uv, 0.0f).a >= cutoff;
}
#endif
