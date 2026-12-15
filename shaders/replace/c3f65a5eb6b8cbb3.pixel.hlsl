// c3f65a5eb6b8cbb3, pixel, drawn with vertex program 022926508d7aa8ba (the translation's).
// It sorts items (one item per instance; what kind of item is not read here) into 32 depth slices per cell of a
// 2-D grid, as bits: the pixel is a cell, its x and y (0x48, 0x4c) the address of the views it writes and,
// over the grid's size, the cell's corner rays.
//
// What it reads. User data dword 8 is table A, dword 9 table B (ud[2].x, .y). The instance's index TEXCOORD3
// (flat, 0x44) selects its record in the buffer at B +0 (s[40:43], 0x30; 136 bytes a record in the translation):
// dword 3 (0x58), whose bits 0-8 are the item's number n; dwords 32 and 33 (0x60), the item's depth range;
// three rows of 3 dwords at 0, 16, 32 and four of 4 at 48, 64, 80, 96 (0x150-0x180), which the box test reads. The constant view
// at A +0xc80 (s[36:39], 0x28) holds per item 9 rows of 16 bytes from row 9n: row 9n+3 (0x84; .x bits 16-31 an
// f16 tested against 0 at 0xd8, .w bits 0-1 the item's type (0xbc) and bit 2 its test (0x190)), rows 9n+2, 7,
// 8, 9, 10 (0x720-0x744); and at dwords 0, 1 the grid's size (0x188) and 4, 5 the depth range of the slices
// (0xa4). The view at B +0x20 (s[44:47], 0x8c): dword 0x34 (0x9c) and the rows at 0x10, 0x1c, 0x28 that make
// the cell's corner rays (0x198-0x1a8, 0x22c-0x270). The texture at A +0x6c0 (0x3c), its .y at the cell (0x7c):
// the far end of the cell's slices, clamped by dword 0x34 and dword 5 (0xb0 v_med3_f32).
//
// What it writes. No target (0x179c exp null). Image atomics OR: the 3-D view at B +0x60 (s[12:19], 0x274) at
// the cell and layer 6i + (n >> 5) the bit n & 31 (0xbdc), at layer 6i + 5 the bit n >> 5 (0xbe8); the 2-D view
// at B +0x80 (s[28:35], 0x284) at the cell the bit i (0xbf4); for an item of type 1 whose row 9n+10 is all
// zeros (0x7c8-0x804) and that passes the second test (0xb28-0xb9c), the 2-D view at B +0x40 (s[20:27], 0x27c)
// the bit i (0xc14). i is the slice. Each is made where the slice passes the item's test: with bit 2 clear, one
// on rows 9n+2 and 9n+7 to 9n+10 (0x984-0xa88); with it set, one on the record's box (0xa90-0xb24), then the
// second.
//
// The code. Two copies of one body (the console's own: type 0 at 0xc8-0xc38, any other type at 0xc3c-0x1798;
// type 0 also needs the f16 not 0, 0xd8-0xe4). Each takes the slices from s = the cell's depth less dword 4 and
// the item's depth range (0xec-0x138): start = uint(min(31, 32 * saturate((near - d4) / s))), end = uint(min(31,
// 32 * saturate((min(depth, far) - d4) / s))), and runs only where start <= end (0x13c, 0xc9c) and the item's
// near depth is below the cell's (0xc4, 0xc44).
//
// The loops. Each copy loops over the slices i = start .. end (type 0: 0x838-0xc34, entered at 0x840 by the
// branch at 0x830; other types: 0x1398-0x1794, entered at 0x13a0 by the branch at 0x1394). The console's exit is
// the one exit: i + 1 > end (0xc28, 0x1788 v_cmpx_gt_u32; the lane leaves the loop's EXEC, 0xc30, 0x1790).
// end is not written in the loop. start and end are integers 0 to 31 whatever the data: saturate makes 0 to 1
// (a NaN 0), times 32 0 to 32, min with 31 (0x124-0x12c, 0xc84-0xc8c) 0 to 31, the conversion an integer (0x134,
// 0x138, 0xc94, 0xc98). So each loop makes end - start + 1 passes, 32 at most, and ends for any buffer,
// texture or constant (a null view's zeros too). No other loop. The translator's guard (a counter against 128
// that discards the pixel, in the present translation) is not in this file.
//
// Made from: the translation saved by a build whose translator had no guard, decompiled.
// The present translation is that
// code with the guard and with three table words and two t253 shifts read again in each copy.
// The bindings and the signature are restored, Saturate is saturate, vector
// loads are one LoadN. Names are the decompile's.
//
// The interface is the translation's (README "The one rule"): user data b0 space0, 12 dwords; t252 and t253
// space1; views from the heap typed as the translation's handles. The signature is the translation's: SV_Position
// (register 0, xyzw, x and y read, noperspective), TEXCOORD3 (register 1, x, uint, nointerpolation); no outputs.
//
// Wave operations: none, in the listing (no first-lane read, ballot, DPP or group-shared access) and in the
// translation.
//
// Reads:
// - the tables' lists (t252): no bound on their offset, ((ud + K) >> 5) << 2 being below 2^29;
// - the slots of B +0x60, +0x80 and +0x40 are read once, before each copy's loop (the console's s_load_dwordx8 at
//   0x274-0x284 and 0xdd8-0xde8, before its loop), not on every slice that hits; each keeps min(word, 999999);
// - the index into t253 keeps min(word, 2097151), after which its second bound (2147483584) never applies.
//
// Float forms: the host's plain form where the form shows the two give the same value:
// - 4 v_min_f32 with 31 (0x124, 0x12c, 0xc84, 0xc8c): the select for two zeros tests 31's bits or'ed with the
//   value's, never a zero; min(31, x);
// - 4 v_mul_legacy_f32 by 32 (0x114, 0x11c, 0xc74, 0xc7c) of a saturate, finite: only the sign of a zero
//   differs, and the one reader is min(31, x) then the conversion to an integer, which gives 0 for either; 32 * x;
// - 6 v_max_f32 of 0 and x (0xb3c, 0xb60, 0xb78, 0x169c, 0x16c0, 0x16d8): +0 for +-0 and a NaN, x above 0, +0
//   below; max_zero(x).
//
// Kept as the translation has it, with the reason:
// - the offsets through B +0 and B +0x20, base + k with its wrap test and min(x, 2147483584): base is the
//   view's t253 shift or, for a constant view, its list word << 4, which the listing does not bound, and at
//   B +0 k is TEXCOORD3 * 136 plus the field, the index not bounded either; the constant view A +0xc80's
//   offsets min(base + row, 2147483584), base its list word << 4;
// - x of the image atomics' address, min(x, 2147483584): x is the cell's position, which the listing takes from
//   the rasterizer and does not bound;
// - every other legacy multiply, min/max select and median: an operand is a title constant or a value made from
//   one, which the listing does not show finite, or not 0 where the other is infinite or NaN, and the sign of a
//   zero is not shown unread.
//
// Not established:
// - The decompile is taken to compute what the translation computes (dxil-spirv and SPIRV-Cross); the results
//   were not compared with the translation's or the console's by running either. The compiled atomics and loads
//   match in number those of the translation without the guard but for one atomic, its slot's read and the
//   second test that feeds only it: 0xc14's in the copy for type 0, where its condition (type 1, 0x1c0 and
//   0x804) cannot hold; the compiler drops it (8 atomics and 90 loads there, 7 and 89 here; the present
//   translation reads 10 more, its repeated table words and shifts).
// - The t253 shift is taken to be 0, 4, 8 or 12 as the README states.
// - v_rcp_f32, v_rsq_f32, v_sqrt_f32 and the conversions are the host's, which may differ from the console's in
//   the last bits and out of range; the console's fused multiply-adds are mad, which the host may round as a
//   multiply and an add.
// - What the items are (lights, volumes, decals) and what the two tests stand for is not read here.

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };   // ud[2].x table A (dword 8), .y table B (dword 9)

ByteAddressBuffer _27 : register(t252, space1);   // the tables' lists of view slots
ByteAddressBuffer _31 : register(t253, space1);   // per slot, the raw view's shift

// Requires (base & 15u) == 0u and (off & 15u) == 0u; preserves exact MAX_BYTE (0x7fffffc0) clamp semantics.
uint4 load4_cb(ByteAddressBuffer b, uint base, uint off)
{
    uint a = base + off;
    return (a < 2147483584u) ? b.Load4(a) : b.Load(2147483584u).xxxx;
}
uint3 load3_cb(ByteAddressBuffer b, uint base, uint off)
{
    uint a = base + off;
    return (a < 2147483584u) ? b.Load3(a) : b.Load(2147483584u).xxx;
}

ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
// The translation's image atomics (atomicBinOp OR, its result not read) through the view at heap slot i.
void or_tex3d(uint i, uint3 c, uint v) { RWTexture3D<uint> t = ResourceDescriptorHeap[i]; uint o; InterlockedOr(t[c], v, o); }
void or_tex2d(uint i, uint2 c, uint v) { RWTexture2D<uint> t = ResourceDescriptorHeap[i]; uint o; InterlockedOr(t[c], v, o); }

// The console's v_max_f32 of 0 and x as the translation gives it: +0 for +-0 and a NaN, x above 0.
float max_zero(float x) { return x > 0.0f ? x : 0.0f; }

static float4 gl_FragCoord;
static uint TEXCOORD_3;

// The translation's signature: SV_Position (register 0, xyzw, x and y read, noperspective), TEXCOORD3 (register
// 1, x, uint, nointerpolation); no outputs.
struct SPIRV_Cross_Input
{
    noperspective float4 gl_FragCoord : SV_Position;
    nointerpolation uint TEXCOORD_3 : TEXCOORD3;
};

uint spvPackHalf2x16(float2 value)
{
    uint2 Packed = f32tof16(value);
    return Packed.x | (Packed.y << 16);
}

float2 spvUnpackHalf2x16(uint value)
{
    return f16tof32(uint2(value & 0xffff, value >> 16));
}

void frag_main()
{
    uint4 _54 = ud[2];
    uint _55 = _54.y;
    uint _57 = uint(gl_FragCoord.y);
    uint _58 = uint(gl_FragCoord.x);
    uint _59 = TEXCOORD_3 * 136u;
    uint _61 = _59 + 12u;
    uint _74 = asuint(asfloat(_27.Load<uint>((((_55 >> 5u) << 2u) >> 2u) * 4 + 0)));
    bool _78 = (_74 >> 31u) != 0u;
    uint _92 = _78 ? (_74 << 4u) : asuint(asfloat(_31.Load<uint>(((min(_74, 2097151u) << 2u) >> 2u) * 4 + 0)));
    uint _93 = _61 + _92;
    uint _96 = min((_78 ? 606783u : _74), 999999u);
    uint _105 = asuint(asfloat(heap_bab(_96).Load<uint>((min(((_93 < _92) ? _61 : _93), 2147483584u) >> 2u) * 4 + 0)));
    uint _106 = _59 + 128u;
    uint _108 = _106 + _92;
    uint _112 = min(((_108 < _92) ? _106 : _108), 2147483584u) >> 2u;
    float2 _121 = asfloat(heap_bab(_96).Load2(_112 * 4));
    float _122 = _121.x;
    uint _123 = asuint(_122);
    float _124 = _121.y;
    uint _125 = asuint(_124);
    uint _126 = 511u & _105;
    uint _131 = ((_126 << 8u) >> 8u) * 9u;
    uint _134 = _54.x;
    float4 _149 = heap_tex2d(min(asuint(asfloat(_27.Load<uint>(((((_134 + 1728u) >> 5u) << 2u) >> 2u) * 4 + 0))), 999999u)).Load(int3(uint2(_58, _57), 0u));
    float _151 = _149.y;
    uint _153 = (_131 + 3u) * 16u;
    uint _164 = asuint(asfloat(_27.Load<uint>(((((_134 + 3200u) >> 5u) << 2u) >> 2u) * 4 + 0)));
    bool _166 = (_164 >> 31u) != 0u;
    uint _169 = _166 ? (_164 << 4u) : 0u;
    uint _170 = min((_166 ? 606783u : _164), 999999u);
    uint _189 = asuint(asfloat(heap_bab(_170).Load<uint>((min((_169 + ((_153 + 12u) & 4294967292u)), 2147483584u) >> 2u) * 4 + 0)));
    uint _199 = asuint(asfloat(_27.Load<uint>(((((_55 + 32u) >> 5u) << 2u) >> 2u) * 4 + 0)));
    bool _201 = (_199 >> 31u) != 0u;
    uint _204 = min((_201 ? 606783u : _199), 999999u);
    uint _214 = _201 ? (_199 << 4u) : asuint(asfloat(_31.Load<uint>(((min(_199, 2097151u) << 2u) >> 2u) * 4 + 0)));
    uint _215 = 52u + _214;
    float _223 = asfloat(heap_bab(_204).Load<uint>((min(((_215 < _214) ? 52u : _215), 2147483584u) >> 2u) * 4 + 0));
    uint _227 = min((_169 + 16u), 2147483584u) >> 2u;
    float2 _234 = asfloat(heap_bab(_170).Load2(_227 * 4));
    float _235 = _234.x;
    float _236 = _234.y;
    float _238 = min(_151, _223);
    float _253 = ((((asuint(_151) & 2147483647u) > 2139095040u) || ((asuint(_223) & 2147483647u) > 2139095040u)) || ((asuint(_236) & 2147483647u) > 2139095040u)) ? min(_238, _236) : max(_238, min(max(_151, _223), _236));
    uint _254 = asuint(_253);
    uint _255 = _189 & 3u;
    bool _256 = _122 < _253;
    bool _257 = 0u == _255;
    bool run = _256;
    if (_257)
    {
        bool _263 = 0.0f != spvUnpackHalf2x16((asuint(asfloat(heap_bab(_170).Load<uint>((min((_169 + (_153 & 4294967292u)), 2147483584u) >> 2u) * 4 + 0))) >> 16u) & 65535u).x;
        run = _256 && _263;
    }
    if (run)
    {
        precise float _268 = _253 - _235;
        uint _270 = _254 | _125;
        precise float _275 = _122 - _235;
        precise float _276 = 1.0f / _268;
        precise float _278 = (((_270 & 2147483647u) == 0u) ? asfloat(_270) : min(_253, _124)) - _235;
        precise float _279 = _278 * _276;
        bool _281 = _276 == 0.0f;
        float _284 = saturate(((_278 == 0.0f) || _281) ? 0.0f : _279);
        precise float _285 = _276 * _275;
        float _289 = saturate((_281 || (_275 == 0.0f)) ? 0.0f : _285);
        precise float _290 = 32.0f * _284;
        float _293 = _290;
        precise float _295 = 32.0f * _289;
        float _297 = _295;
        uint _313 = uint(min(31.0f, _293));
        uint _314 = uint(min(31.0f, _297));
        uint _3655;
        uint _3657;
        uint _3659;
        uint _3661;
        uint _3663;
        uint _3665;
        uint _3667;
        uint _3669;
        uint _3671;
        if (_314 <= _313)
        {
            uint slot_b60 = min(asuint(asfloat(_27.Load<uint>(((((_55 + 96u) >> 5u) << 2u) >> 2u) * 4 + 0))), 999999u);
            uint slot_b80 = min(asuint(asfloat(_27.Load<uint>(((((_55 + 128u) >> 5u) << 2u) >> 2u) * 4 + 0))), 999999u);
            uint slot_b40 = min(asuint(asfloat(_27.Load<uint>(((((_55 + 64u) >> 5u) << 2u) >> 2u) * 4 + 0))), 999999u);
            uint _316 = _59 + _92;
            uint _320 = min(((_316 < _92) ? _59 : _316), 2147483584u) >> 2u;
            float3 _332 = asfloat(heap_bab(_96).Load3(_320 * 4));
            float _333 = _332.x;
            float _334 = _332.y;
            float _335 = _332.z;
            uint _336 = _59 + 16u;
            uint _337 = _336 + _92;
            uint _341 = min(((_337 < _92) ? _336 : _337), 2147483584u) >> 2u;
            float3 _351 = asfloat(heap_bab(_96).Load3(_341 * 4));
            float _352 = _351.x;
            float _353 = _351.y;
            float _354 = _351.z;
            uint _355 = _59 + 32u;
            uint _356 = _355 + _92;
            uint _360 = min(((_356 < _92) ? _355 : _356), 2147483584u) >> 2u;
            float3 _370 = asfloat(heap_bab(_96).Load3(_360 * 4));
            float _371 = _370.x;
            float _372 = _370.y;
            float _373 = _370.z;
            uint _374 = _59 + 48u;
            uint _376 = _374 + _92;
            uint _380 = min(((_376 < _92) ? _374 : _376), 2147483584u) >> 2u;
            float4 _393 = asfloat(heap_bab(_96).Load4(_380 * 4));
            float _394 = _393.x;
            float _395 = _393.y;
            float _396 = _393.z;
            float _397 = _393.w;
            uint _398 = _59 + 96u;
            uint _400 = _398 + _92;
            uint _404 = min(((_400 < _92) ? _398 : _400), 2147483584u) >> 2u;
            float4 _417 = asfloat(heap_bab(_96).Load4(_404 * 4));
            float _418 = _417.x;
            float _419 = _417.y;
            float _420 = _417.z;
            float _421 = _417.w;
            uint _422 = _59 + 64u;
            uint _424 = _422 + _92;
            uint _428 = min(((_424 < _92) ? _422 : _424), 2147483584u) >> 2u;
            float4 _441 = asfloat(heap_bab(_96).Load4(_428 * 4));
            float _442 = _441.x;
            float _443 = _441.y;
            float _444 = _441.z;
            float _445 = _441.w;
            uint _446 = _59 + 80u;
            uint _448 = _446 + _92;
            uint _452 = min(((_448 < _92) ? _446 : _448), 2147483584u) >> 2u;
            float4 _465 = asfloat(heap_bab(_96).Load4(_452 * 4));
            float _466 = _465.x;
            float _467 = _465.y;
            float _468 = _465.z;
            float _469 = _465.w;
            uint _471 = min(_169, 2147483584u) >> 2u;
            float2 _478 = asfloat(heap_bab(_170).Load2(_471 * 4));
            ByteAddressBuffer bab204 = heap_bab(_204);
            uint _214_16 = 16u + _214;
            float4 _204_r1, _204_r2;
            float _204_r3;
            [branch] if ((_214 & 3u) == 0u && _214_16 >= _214 && _214_16 <= 2147483552u)
            {
                _204_r1 = asfloat(bab204.Load4(_214_16));
                _204_r2 = asfloat(bab204.Load4(_214_16 + 16u));
                _204_r3 = asfloat(bab204.Load(_214_16 + 32u));
            }
            else
            {
                uint _483 = 16u + _214;
                uint _491 = 20u + _214;
                uint _500 = 24u + _214;
                uint _509 = 28u + _214;
                uint _544 = 32u + _214;
                uint _552 = 36u + _214;
                uint _518 = 40u + _214;
                uint _527 = 44u + _214;
                uint _536 = 48u + _214;
                _204_r1 = asfloat(uint4(
                    bab204.Load<uint>((min(((_483 < _214) ? 16u : _483), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_491 < _214) ? 20u : _491), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_500 < _214) ? 24u : _500), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_509 < _214) ? 28u : _509), 2147483584u) >> 2u) * 4 + 0)));
                _204_r2 = asfloat(uint4(
                    bab204.Load<uint>((min(((_544 < _214) ? 32u : _544), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_552 < _214) ? 36u : _552), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_518 < _214) ? 40u : _518), 2147483584u) >> 2u) * 4 + 0),
                    bab204.Load<uint>((min(((_527 < _214) ? 44u : _527), 2147483584u) >> 2u) * 4 + 0)));
                _204_r3 = asfloat(bab204.Load<uint>((min(((_536 < _214) ? 48u : _536), 2147483584u) >> 2u) * 4 + 0));
            }
            float _490 = _204_r1.x;
            float _499 = _204_r1.y;
            float _508 = _204_r1.z;
            float _517 = _204_r1.w;
            float _551 = _204_r2.x;
            float _560 = _204_r2.y;
            float _526 = _204_r2.z;
            float _535 = _204_r2.w;
            float _543 = _204_r3;
            float _561 = float(_57);
            bool _562 = 0u == ((_189 >> 2u) & 1u);
            float _563 = float(_58);
            bool _564 = 1u == _255;
            precise float _567 = 1.0f + _561;
            precise float _569 = 1.0f + _563;
            uint _574 = _126 >> 5u;
            uint _576 = 1u << (_105 & 31u);
            precise float _577 = 1.0f / _478.y;
            precise float _578 = 1.0f / _478.x;
            precise float _579 = _561 * _577;
            bool _581 = _577 == 0.0f;
            precise float _584 = _567 * _577;
            precise float _588 = _563 * _578;
            bool _590 = _578 == 0.0f;
            precise float _593 = _569 * _578;
            float _597 = mad(((_561 == 0.0f) || _581) ? 0.0f : _579, -2.0f, 1.0f);
            float _599 = mad(((_567 == 0.0f) || _581) ? 0.0f : _584, -2.0f, 1.0f);
            float _600 = mad(((_563 == 0.0f) || _590) ? 0.0f : _588, 2.0f, -1.0f);
            float _603 = mad(((_569 == 0.0f) || _590) ? 0.0f : _593, 2.0f, -1.0f);
            float _610 = mad(_490, _600, mad(_597, _499, _508));
            float _612 = mad(_517, _600, mad(_597, _551, _560));
            float _613 = mad(_526, _600, mad(_597, _535, _543));
            float _615 = mad(_490, _603, mad(_599, _499, _508));
            float _617 = mad(_526, _603, mad(_599, _535, _543));
            float _618 = mad(_517, _603, mad(_599, _551, _560));
            precise float _619 = _353 * _353;
            bool _620 = _353 == 0.0f;
            precise float _622 = _372 * _372;
            bool _623 = _372 == 0.0f;
            precise float _625 = 1.0f + _419;
            precise float _626 = 1.0f + _418;
            precise float _627 = 1.0f - _419;
            precise float _628 = 1.0f - _418;
            precise float _630 = _625 * _442;
            bool _631 = _625 == 0.0f;
            bool _632 = _442 == 0.0f;
            precise float _635 = _626 - _421;
            precise float _636 = _625 * _443;
            bool _637 = _443 == 0.0f;
            precise float _640 = _626 + _421;
            precise float _641 = _625 * _444;
            bool _642 = _444 == 0.0f;
            precise float _645 = _627 * _442;
            bool _646 = _627 == 0.0f;
            precise float _649 = _635 * _394;
            bool _650 = _635 == 0.0f;
            bool _651 = _394 == 0.0f;
            precise float _654 = _635 * _395;
            bool _655 = _395 == 0.0f;
            precise float _658 = _640 * _395;
            bool _659 = _640 == 0.0f;
            float _661 = (_659 || _655) ? 0.0f : _658;
            precise float _662 = (-0.0f) - ((_631 || _632) ? 0.0f : _630);
            precise float _665 = (-0.0f) - ((_631 || _637) ? 0.0f : _636);
            precise float _667 = _635 * _396;
            bool _668 = _396 == 0.0f;
            precise float _671 = (-0.0f) - ((_631 || _642) ? 0.0f : _641);
            precise float _673 = _640 * _394;
            float _675 = (_659 || _651) ? 0.0f : _673;
            precise float _676 = _640 * _396;
            float _678 = (_659 || _668) ? 0.0f : _676;
            precise float _680 = (-0.0f) - _661;
            precise float _682 = (-0.0f) - _625;
            precise float _683 = (-0.0f) - ((_650 || _651) ? 0.0f : _649);
            precise float _687 = (-0.0f) - _675;
            precise float _689 = (-0.0f) - _678;
            precise float _691 = (-0.0f) - ((_650 || _655) ? 0.0f : _654);
            precise float _693 = (-0.0f) - ((_650 || _668) ? 0.0f : _667);
            precise float _695 = _628 - _421;
            precise float _696 = _628 + _421;
            precise float _697 = _627 * _443;
            precise float _700 = _627 * _444;
            precise float _703 = 1.0f - _420;
            precise float _704 = (-0.0f) - ((_646 || _632) ? 0.0f : _645);
            precise float _706 = _695 * _394;
            bool _707 = _695 == 0.0f;
            precise float _710 = (-0.0f) - ((_646 || _637) ? 0.0f : _697);
            precise float _712 = _695 * _395;
            precise float _715 = _695 * _396;
            precise float _718 = (-0.0f) - ((_646 || _642) ? 0.0f : _700);
            precise float _720 = _696 * _394;
            bool _721 = _696 == 0.0f;
            float _723 = (_721 || _651) ? 0.0f : _720;
            precise float _724 = _696 * _395;
            float _726 = (_721 || _655) ? 0.0f : _724;
            precise float _727 = _696 * _396;
            float _729 = (_721 || _668) ? 0.0f : _727;
            precise float _730 = 1.0f + _420;
            precise float _735 = (-0.0f) - _723;
            precise float _737 = (-0.0f) - _726;
            precise float _739 = (-0.0f) - _729;
            precise float _741 = (-0.0f) - _627;
            precise float _742 = (-0.0f) - ((_707 || _651) ? 0.0f : _706);
            precise float _744 = (-0.0f) - _730;
            precise float _756 = (-0.0f) - _703;
            precise float _758 = mad(_744, _466, mad(_627, _442, _723)) + _397;
            precise float _759 = mad(_744, _467, mad(_627, _443, _726)) + _445;
            precise float _760 = mad(_744, _466, mad(_627, _442, _735)) + _397;
            precise float _761 = (-0.0f) - ((_707 || _655) ? 0.0f : _712);
            precise float _764 = mad(_744, _467, mad(_627, _443, _737)) + _445;
            precise float _765 = (-0.0f) - ((_707 || _668) ? 0.0f : _715);
            precise float _767 = mad(_744, _468, mad(_627, _444, _739)) + _469;
            float _768 = rsqrt(mad(_354, _354, mad(_352, _352, _620 ? 0.0f : _619)));
            float _773 = rsqrt(mad(_373, _373, mad(_371, _371, _623 ? 0.0f : _622)));
            precise float _780 = mad(_703, _466, mad(_682, _442, _683)) + _397;
            precise float _782 = mad(_703, _467, mad(_682, _443, _691)) + _445;
            precise float _784 = mad(_756, _466, mad(_695, _394, _704)) + _397;
            precise float _785 = mad(_744, _468, mad(_627, _444, _729)) + _469;
            precise float _786 = mad(_756, _466, mad(_741, _442, _742)) + _397;
            precise float _788 = mad(_703, _466, mad(_635, _394, _662)) + _397;
            precise float _789 = mad(_703, _467, mad(_635, _395, _665)) + _445;
            precise float _790 = mad(_730, _466, mad(_625, _442, _675)) + _397;
            precise float _791 = mad(_730, _466, mad(_625, _442, _687)) + _397;
            precise float _792 = _773 * _371;
            bool _793 = _773 == 0.0f;
            float _796 = (_793 || (_371 == 0.0f)) ? 0.0f : _792;
            precise float _797 = _773 * _372;
            float _799 = (_793 || _623) ? 0.0f : _797;
            precise float _800 = mad(_730, _467, mad(_625, _443, _661)) + _445;
            precise float _801 = _773 * _373;
            float _804 = (_793 || (_373 == 0.0f)) ? 0.0f : _801;
            precise float _805 = mad(_730, _467, mad(_625, _443, _680)) + _445;
            precise float _806 = mad(_756, _467, mad(_695, _395, _710)) + _445;
            precise float _807 = mad(_756, _467, mad(_741, _443, _761)) + _445;
            precise float _808 = _768 * _352;
            bool _809 = _768 == 0.0f;
            float _812 = (_809 || (_352 == 0.0f)) ? 0.0f : _808;
            precise float _814 = mad(_730, _468, mad(_625, _444, _689)) + _469;
            precise float _815 = mad(_703, _468, mad(_682, _444, _693)) + _469;
            precise float _816 = mad(_703, _468, mad(_635, _396, _671)) + _469;
            precise float _817 = mad(_756, _468, mad(_741, _444, _765)) + _469;
            precise float _818 = _768 * _353;
            float _820 = (_809 || _620) ? 0.0f : _818;
            precise float _822 = mad(_730, _468, mad(_625, _444, _678)) + _469;
            precise float _823 = mad(_756, _468, mad(_695, _396, _718)) + _469;
            precise float _824 = _768 * _354;
            float _827 = (_809 || (_354 == 0.0f)) ? 0.0f : _824;
            precise float _828 = _804 * _812;
            precise float _833 = _789 - _334;
            precise float _834 = _807 - _334;
            precise float _835 = _816 - _335;
            precise float _836 = _784 - _333;
            precise float _837 = _806 - _334;
            precise float _838 = _799 * _827;
            bool _839 = _799 == 0.0f;
            precise float _843 = _800 - _334;
            precise float _844 = _767 - _335;
            precise float _845 = (-0.0f) - (((_804 == 0.0f) || (_812 == 0.0f)) ? 0.0f : _828);
            float _846 = mad(_796, _827, _845);
            precise float _847 = _764 - _334;
            precise float _848 = _788 - _333;
            precise float _849 = _833 * _820;
            bool _850 = _833 == 0.0f;
            bool _851 = _820 == 0.0f;
            precise float _854 = _833 * _799;
            precise float _857 = _823 - _335;
            precise float _858 = _796 * _820;
            precise float _862 = _790 - _333;
            precise float _863 = _822 - _335;
            precise float _864 = _759 - _334;
            precise float _865 = _785 - _335;
            precise float _866 = _843 * _820;
            bool _867 = _843 == 0.0f;
            precise float _870 = _760 - _333;
            precise float _871 = (-0.0f) - ((_839 || (_827 == 0.0f)) ? 0.0f : _838);
            float _872 = mad(_804, _820, _871);
            precise float _873 = _843 * _799;
            precise float _876 = _846 * _846;
            bool _877 = _846 == 0.0f;
            precise float _879 = _814 - _335;
            precise float _880 = _815 - _335;
            precise float _881 = _817 - _335;
            precise float _882 = _847 * _820;
            bool _883 = _847 == 0.0f;
            precise float _886 = _786 - _333;
            precise float _887 = _834 * _820;
            bool _888 = _834 == 0.0f;
            precise float _891 = _782 - _334;
            precise float _898 = _791 - _333;
            precise float _899 = _805 - _334;
            precise float _900 = (-0.0f) - (((_796 == 0.0f) || _851) ? 0.0f : _858);
            float _901 = mad(_799, _812, _900);
            precise float _903 = _837 * _820;
            bool _904 = _837 == 0.0f;
            precise float _907 = _758 - _333;
            precise float _908 = _899 * _820;
            bool _909 = _899 == 0.0f;
            precise float _912 = _780 - _333;
            precise float _913 = _891 * _820;
            bool _914 = _891 == 0.0f;
            precise float _917 = _864 * _820;
            bool _918 = _864 == 0.0f;
            float _921 = mad(_835, _827, mad(_848, _812, (_850 || _851) ? 0.0f : _849));
            uint _922 = asuint(_921);
            float _923 = mad(_863, _827, mad(_862, _812, (_867 || _851) ? 0.0f : _866));
            uint _924 = asuint(_923);
            float _925 = mad(_835, _804, mad(_848, _796, (_850 || _839) ? 0.0f : _854));
            uint _926 = asuint(_925);
            float _927 = mad(_863, _804, mad(_862, _796, (_867 || _839) ? 0.0f : _873));
            uint _928 = asuint(_927);
            float _929 = mad(_844, _827, mad(_870, _812, (_883 || _851) ? 0.0f : _882));
            uint _930 = asuint(_929);
            float _931 = mad(_881, _827, mad(_886, _812, (_888 || _851) ? 0.0f : _887));
            uint _932 = asuint(_931);
            uint _939 = _922 | _924;
            bool _941 = (_939 & 2147483647u) == 0u;
            float _943 = _941 ? asfloat(_939) : min(_921, _923);
            float _948 = _941 ? asfloat(_922 & _924) : max(_921, _923);
            uint _949 = asuint(_948);
            uint _951 = _926 | _928;
            bool _953 = (_951 & 2147483647u) == 0u;
            float _955 = _953 ? asfloat(_951) : min(_925, _927);
            float _960 = _953 ? asfloat(_926 & _928) : max(_925, _927);
            uint _961 = asuint(_960);
            uint _963 = _930 | _932;
            bool _965 = (_963 & 2147483647u) == 0u;
            float _967 = _965 ? asfloat(_963) : min(_929, _931);
            float _972 = _965 ? asfloat(_930 & _932) : max(_929, _931);
            uint _973 = asuint(_972);
            float _974 = rsqrt(mad(_901, _901, mad(_872, _872, _877 ? 0.0f : _876)));
            float _975 = mad(_857, _827, mad(_836, _812, (_904 || _851) ? 0.0f : _903));
            uint _976 = asuint(_975);
            float _977 = mad(_865, _827, mad(_907, _812, (_918 || _851) ? 0.0f : _917));
            uint _978 = asuint(_977);
            float _979 = mad(_879, _827, mad(_898, _812, (_909 || _851) ? 0.0f : _908));
            uint _980 = asuint(_979);
            float _981 = mad(_880, _827, mad(_912, _812, (_914 || _851) ? 0.0f : _913));
            uint _982 = asuint(_981);
            precise float _983 = _891 * _799;
            precise float _986 = _847 * _799;
            uint _990 = _976 | _978;
            bool _992 = (_990 & 2147483647u) == 0u;
            float _994 = _992 ? asfloat(_990) : min(_975, _977);
            uint _997 = asuint(_994) | asuint(_967);
            float _1001 = ((_997 & 2147483647u) == 0u) ? asfloat(_997) : min(_994, _967);
            precise float _1003 = _834 * _799;
            uint _1007 = _980 | _982;
            bool _1009 = (_1007 & 2147483647u) == 0u;
            float _1011 = _1009 ? asfloat(_1007) : min(_979, _981);
            precise float _1013 = _846 * _974;
            bool _1014 = _974 == 0.0f;
            float _1016 = (_877 || _1014) ? 0.0f : _1013;
            precise float _1017 = _872 * _974;
            float _1020 = ((_872 == 0.0f) || _1014) ? 0.0f : _1017;
            precise float _1021 = _837 * _799;
            precise float _1024 = _899 * _799;
            uint _1028 = asuint(_943) | asuint(_1011);
            float _1032 = ((_1028 & 2147483647u) == 0u) ? asfloat(_1028) : min(_943, _1011);
            uint _1035 = asuint(_1032) | asuint(_1001);
            precise float _1040 = _833 * _1016;
            bool _1041 = _1016 == 0.0f;
            precise float _1044 = _864 * _799;
            precise float _1051 = _891 * _1016;
            precise float _1054 = _847 * _1016;
            precise float _1061 = _864 * _1016;
            precise float _1064 = _834 * _1016;
            precise float _1067 = _901 * _974;
            float _1070 = ((_901 == 0.0f) || _1014) ? 0.0f : _1067;
            precise float _1071 = _837 * _1016;
            float _1075 = mad(_844, _804, mad(_870, _796, (_883 || _839) ? 0.0f : _986));
            uint _1076 = asuint(_1075);
            float _1078 = mad(_881, _804, mad(_886, _796, (_888 || _839) ? 0.0f : _1003));
            uint _1079 = asuint(_1078);
            float _1085 = _992 ? asfloat(_976 & _978) : max(_975, _977);
            uint _1087 = asuint(_1085);
            float _1093 = (((_1087 | _973) & 2147483647u) == 0u) ? asfloat(_1087 & _973) : max(_1085, _972);
            uint _1094 = asuint(_1093);
            float _1095 = mad(_857, _804, mad(_836, _796, (_904 || _839) ? 0.0f : _1021));
            uint _1096 = asuint(_1095);
            float _1097 = mad(_879, _804, mad(_898, _796, (_909 || _839) ? 0.0f : _1024));
            uint _1098 = asuint(_1097);
            float _1099 = mad(_880, _804, mad(_912, _796, (_914 || _839) ? 0.0f : _983));
            uint _1100 = asuint(_1099);
            float _1101 = mad(_865, _804, mad(_907, _796, (_918 || _839) ? 0.0f : _1044));
            uint _1102 = asuint(_1101);
            uint _1104 = _1076 | _1079;
            bool _1106 = (_1104 & 2147483647u) == 0u;
            float _1108 = _1106 ? asfloat(_1104) : min(_1075, _1078);
            float _1113 = _1106 ? asfloat(_1076 & _1079) : max(_1075, _1078);
            uint _1114 = asuint(_1113);
            float _1115 = mad(_844, _1070, mad(_870, _1020, (_883 || _1041) ? 0.0f : _1054));
            uint _1116 = asuint(_1115);
            float _1117 = mad(_881, _1070, mad(_886, _1020, (_888 || _1041) ? 0.0f : _1064));
            uint _1118 = asuint(_1117);
            precise float _1119 = _843 * _1016;
            precise float _1122 = _899 * _1016;
            float _1125 = mad(_880, _1070, mad(_912, _1020, (_914 || _1041) ? 0.0f : _1051));
            uint _1126 = asuint(_1125);
            float _1127 = mad(_857, _1070, mad(_836, _1020, (_904 || _1041) ? 0.0f : _1071));
            uint _1128 = asuint(_1127);
            float _1129 = mad(_865, _1070, mad(_907, _1020, (_918 || _1041) ? 0.0f : _1061));
            uint _1130 = asuint(_1129);
            uint _1132 = _1116 | _1118;
            bool _1134 = (_1132 & 2147483647u) == 0u;
            float _1136 = _1134 ? asfloat(_1132) : min(_1115, _1117);
            uint _1139 = _1096 | _1102;
            bool _1141 = (_1139 & 2147483647u) == 0u;
            float _1143 = _1141 ? asfloat(_1139) : min(_1095, _1101);
            uint _1146 = asuint(_1143) | asuint(_1108);
            float _1150 = ((_1146 & 2147483647u) == 0u) ? asfloat(_1146) : min(_1143, _1108);
            float _1155 = _1134 ? asfloat(_1116 & _1118) : max(_1115, _1117);
            uint _1156 = asuint(_1155);
            float _1160 = _1141 ? asfloat(_1096 & _1102) : max(_1095, _1101);
            uint _1162 = asuint(_1160);
            float _1168 = (((_1162 | _1114) & 2147483647u) == 0u) ? asfloat(_1162 & _1114) : max(_1160, _1113);
            uint _1169 = asuint(_1168);
            uint _1171 = _1098 | _1100;
            bool _1173 = (_1171 & 2147483647u) == 0u;
            float _1176 = _1173 ? asfloat(_1098 & _1100) : max(_1097, _1099);
            uint _1177 = asuint(_1176);
            uint _1181 = _1128 | _1130;
            bool _1183 = (_1181 & 2147483647u) == 0u;
            float _1185 = _1183 ? asfloat(_1181) : min(_1127, _1129);
            uint _1188 = asuint(_1185) | asuint(_1136);
            float _1192 = ((_1188 & 2147483647u) == 0u) ? asfloat(_1188) : min(_1185, _1136);
            float _1197 = _1183 ? asfloat(_1128 & _1130) : max(_1127, _1129);
            uint _1199 = asuint(_1197);
            float _1205 = (((_1199 | _1156) & 2147483647u) == 0u) ? asfloat(_1199 & _1156) : max(_1197, _1155);
            uint _1206 = asuint(_1205);
            float _1209 = _1173 ? asfloat(_1171) : min(_1097, _1099);
            float _1217 = (((_961 | _1177) & 2147483647u) == 0u) ? asfloat(_961 & _1177) : max(_960, _1176);
            uint _1219 = asuint(_1217);
            ByteAddressBuffer bab170 = heap_bab(_170);
            uint _1226 = (8u + _131) * 16u;
            float4 _1226_v = asfloat(load4_cb(bab170, _169, _1226));
            float _1233 = _1226_v.x;
            float _1241 = _1226_v.y;
            float _1249 = _1226_v.z;
            float _1257 = _1226_v.w;
            uint _1258 = (10u + _131) * 16u;
            float4 _1258_v = asfloat(load4_cb(bab170, _169, _1258));
            float _1265 = _1258_v.x;
            float _1273 = _1258_v.y;
            float _1281 = _1258_v.z;
            float _1290 = _1258_v.w;
            float _1294 = _1009 ? asfloat(_980 & _982) : max(_979, _981);
            uint _1295 = asuint(_1294);
            uint _1296 = (7u + _131) * 16u;
            float4 _1296_v = asfloat(load4_cb(bab170, _169, _1296));
            float _1303 = _1296_v.x;
            float _1311 = _1296_v.y;
            float _1319 = _1296_v.z;
            float _1327 = _1296_v.w;
            uint _1328 = (9u + _131) * 16u;
            float4 _1328_v = asfloat(load4_cb(bab170, _169, _1328));
            float _1335 = _1328_v.x;
            float _1343 = _1328_v.y;
            float _1351 = _1328_v.z;
            float _1359 = _1328_v.w;
            uint _1360 = (2u + _131) * 16u;
            float3 _1360_v = asfloat(load3_cb(bab170, _169, _1360));
            float _1367 = _1360_v.x;
            float _1375 = _1360_v.y;
            float _1383 = _1360_v.z;
            float _1384 = mad(_863, _1070, mad(_862, _1020, (_867 || _1041) ? 0.0f : _1119));
            uint _1385 = asuint(_1384);
            float _1386 = mad(_835, _1070, mad(_848, _1020, (_850 || _1041) ? 0.0f : _1040));
            uint _1387 = asuint(_1386);
            float _1388 = mad(_879, _1070, mad(_898, _1020, (_909 || _1041) ? 0.0f : _1122));
            uint _1389 = asuint(_1388);
            uint _1391 = asuint(_955) | asuint(_1209);
            float _1395 = ((_1391 & 2147483647u) == 0u) ? asfloat(_1391) : min(_955, _1209);
            uint _1398 = asuint(_1395) | asuint(_1150);
            precise float _1403 = 0.03125f * _268;
            float _1406 = (_268 == 0.0f) ? 0.0f : _1403;
            precise float _1408 = _617 + _613;
            uint _1410 = _1387 | _1385;
            bool _1412 = (_1410 & 2147483647u) == 0u;
            float _1414 = _1412 ? asfloat(_1410) : min(_1386, _1384);
            uint _1417 = _1389 | _1126;
            bool _1419 = (_1417 & 2147483647u) == 0u;
            float _1421 = _1419 ? asfloat(_1417) : min(_1388, _1125);
            float _1426 = _1419 ? asfloat(_1389 & _1126) : max(_1388, _1125);
            uint _1427 = asuint(_1426);
            float _1431 = _1412 ? asfloat(_1387 & _1385) : max(_1386, _1384);
            uint _1432 = asuint(_1431);
            float _1439 = (((_949 | _1295) & 2147483647u) == 0u) ? asfloat(_949 & _1295) : max(_948, _1294);
            uint _1441 = asuint(_1439);
            precise float _1448 = _615 + _610;
            uint _1450 = asuint(_1414) | asuint(_1421);
            float _1454 = ((_1450 & 2147483647u) == 0u) ? asfloat(_1450) : min(_1414, _1421);
            uint _1457 = asuint(_1454) | asuint(_1192);
            precise float _1462 = ((((_1219 | _1169) & 2147483647u) == 0u) ? asfloat(_1219 & _1169) : max(_1217, _1168)) - (((_1398 & 2147483647u) == 0u) ? asfloat(_1398) : min(_1395, _1150));
            precise float _1463 = _1462 * 0.5f;
            float _1471 = (((_1432 | _1427) & 2147483647u) == 0u) ? asfloat(_1432 & _1427) : max(_1431, _1426);
            uint _1473 = asuint(_1471);
            precise float _1480 = ((((_1441 | _1094) & 2147483647u) == 0u) ? asfloat(_1441 & _1094) : max(_1439, _1093)) - (((_1035 & 2147483647u) == 0u) ? asfloat(_1035) : min(_1032, _1001));
            precise float _1481 = _1480 * 0.5f;
            precise float _1482 = _618 + _612;
            uint _1484 = 1u << (_574 & 31u);
            precise float _1485 = ((((_1473 | _1206) & 2147483647u) == 0u) ? asfloat(_1473 & _1206) : max(_1471, _1205)) - (((_1457 & 2147483647u) == 0u) ? asfloat(_1457) : min(_1454, _1192));
            precise float _1486 = _1485 * 0.5f;
            precise float _1487 = 1.0f / _1257;
            bool _1488 = 0.0f == _1281;
            bool _1489 = 0.0f == _1265;
            bool _1490 = 0.0f == _1273;
            bool _1491 = 0.0f == _1290;
            precise float _1492 = 1.0f / _1327;
            precise float _1497 = 1.0f / _1359;
            float _1498 = asfloat(_1488 ? 953267991u : asuint(_1281));
            precise float _1499 = _1498 + _1498;
            precise float _1500 = _1487 * _1463;
            float _1504 = ((_1487 == 0.0f) || (_1463 == 0.0f)) ? 0.0f : _1500;
            precise float _1505 = _1492 * _1481;
            float _1509 = ((_1492 == 0.0f) || (_1481 == 0.0f)) ? 0.0f : _1505;
            precise float _1510 = 1.0f / _1499;
            precise float _1511 = _1497 * _1486;
            float _1515 = ((_1497 == 0.0f) || (_1486 == 0.0f)) ? 0.0f : _1511;
            uint _1516 = _314;
            uint _1517;
            uint _1593;
            float _1630;
            uint _1631;
            float _1636;
            uint _1637;
            float _1656;
            uint _1657;
            float _1665;
            uint _1666;
            uint _1917 = min(_58, 2147483584u);
            for (;;)
            {
                _1517 = 1u + _1516;
                float _1520 = mad(_1406, float(_1516), _235);
                float _1521 = mad(_1406, float(_1517), _235);
                precise float _1522 = _1520 * _610;
                bool _1523 = _1520 == 0.0f;
                bool _1524 = _610 == 0.0f;
                precise float _1527 = _1520 * _612;
                bool _1528 = _612 == 0.0f;
                precise float _1531 = _1520 * _613;
                bool _1532 = _613 == 0.0f;
                precise float _1535 = _1520 * _615;
                bool _1536 = _615 == 0.0f;
                precise float _1539 = _1520 * _618;
                bool _1540 = _618 == 0.0f;
                precise float _1543 = _1520 * _617;
                bool _1544 = _617 == 0.0f;
                precise float _1547 = _1521 + _1520;
                precise float _1548 = _1521 * _612;
                bool _1549 = _1521 == 0.0f;
                precise float _1552 = _1521 * _610;
                precise float _1555 = _1521 * _615;
                precise float _1558 = _1521 * _618;
                precise float _1561 = _1547 * _1482;
                bool _1562 = _1547 == 0.0f;
                float _1565 = (_1562 || (_1482 == 0.0f)) ? 0.0f : _1561;
                precise float _1566 = _1547 * _1448;
                float _1569 = (_1562 || (_1448 == 0.0f)) ? 0.0f : _1566;
                precise float _1570 = _1547 * _1408;
                float _1573 = (_1562 || (_1408 == 0.0f)) ? 0.0f : _1570;
                precise float _1574 = _1521 * _613;
                precise float _1577 = _1521 * _617;
                precise float _1580 = (-0.0f) - ((_1523 || _1540) ? 0.0f : _1539);
                float _1581 = mad(0.25f, _1565, _1580);
                precise float _1583 = (-0.0f) - ((_1549 || _1528) ? 0.0f : _1548);
                float _1584 = mad(0.25f, _1565, _1583);
                precise float _1585 = (-0.0f) - ((_1523 || _1528) ? 0.0f : _1527);
                float _1586 = mad(0.25f, _1565, _1585);
                precise float _1587 = (-0.0f) - ((_1549 || _1536) ? 0.0f : _1555);
                float _1588 = mad(0.25f, _1569, _1587);
                precise float _1589 = (-0.0f) - ((_1549 || _1540) ? 0.0f : _1558);
                float _1590 = mad(0.25f, _1565, _1589);
                precise float _1591 = (-0.0f) - ((_1523 || _1536) ? 0.0f : _1535);
                float _1592 = mad(0.25f, _1569, _1591);
                _1593 = asuint(_1592);
                precise float _1594 = _1581 * _1581;
                precise float _1597 = (-0.0f) - ((_1549 || _1524) ? 0.0f : _1552);
                float _1598 = mad(0.25f, _1569, _1597);
                precise float _1599 = _1584 * _1584;
                precise float _1602 = (-0.0f) - ((_1523 || _1524) ? 0.0f : _1522);
                float _1603 = mad(0.25f, _1569, _1602);
                precise float _1604 = _1586 * _1586;
                precise float _1607 = _1590 * _1590;
                precise float _1610 = (-0.0f) - ((_1523 || _1544) ? 0.0f : _1543);
                float _1611 = mad(0.25f, _1573, _1610);
                precise float _1613 = (-0.0f) - ((_1549 || _1532) ? 0.0f : _1574);
                float _1614 = mad(0.25f, _1573, _1613);
                precise float _1617 = (-0.0f) - ((_1523 || _1532) ? 0.0f : _1531);
                float _1618 = mad(0.25f, _1573, _1617);
                precise float _1619 = (-0.0f) - ((_1549 || _1544) ? 0.0f : _1577);
                float _1620 = mad(0.25f, _1573, _1619);
                float _1622 = mad(_1611, _1611, mad(_1592, _1592, _1594));
                uint _1623 = asuint(_1622);
                float _1624 = mad(_1614, _1614, mad(_1598, _1598, _1599));
                uint _1625 = asuint(_1624);
                float _1626 = mad(_1618, _1618, mad(_1603, _1603, _1604));
                uint _1627 = asuint(_1626);
                precise float _1628 = 0.25f * _1565;
                _1630 = _1628;
                _1631 = asuint(_1630);
                float _1632 = mad(_1620, _1620, mad(_1588, _1588, _1607));
                uint _1633 = asuint(_1632);
                precise float _1634 = 0.25f * _1573;
                _1636 = _1634;
                _1637 = asuint(_1636);
                float _1644 = max(_1626, _1624);
                uint _1646 = asuint(_1644);
                float _1652 = max(_1644, _1622);
                uint _1653 = asuint(_1652);
                precise float _1654 = 0.25f * _1569;
                _1656 = _1654;
                _1657 = asuint(_1656);
                _1665 = sqrt(max(_1652, _1632));
                _1666 = asuint(_1665);
                uint _1784;
                uint _1785;
                uint _1786;
                uint _1787;
                uint _1788;
                if (_562)
                {
                    precise float _1667 = _1375 - _1630;
                    precise float _1668 = _1367 - _1656;
                    precise float _1669 = _1383 - _1636;
                    precise float _1670 = _1667 * _1667;
                    bool _1671 = _1667 == 0.0f;
                    float _1674 = mad(_1669, _1669, mad(_1668, _1668, _1670));
                    float _1675 = rsqrt(_1674);
                    float _1676 = sqrt(_1674);
                    precise float _1678 = _1675 * _1668;
                    bool _1679 = _1675 == 0.0f;
                    precise float _1683 = _1675 * _1667;
                    uint _1687 = asuint(_1676) | _1666;
                    float _1691 = min(_1676, _1665);
                    precise float _1693 = _1675 * _1669;
                    precise float _1698 = mad((_1679 || (_1668 == 0.0f)) ? 0.0f : _1678, _1691, _1656) - _1367;
                    precise float _1700 = mad((_1679 || _1671) ? 0.0f : _1683, _1691, _1630) - _1375;
                    precise float _1701 = _1698 * _1319;
                    bool _1702 = _1698 == 0.0f;
                    precise float _1706 = _1698 * _1311;
                    precise float _1710 = mad((_1679 || (_1669 == 0.0f)) ? 0.0f : _1693, _1691, _1636) - _1383;
                    precise float _1711 = _1698 * _1303;
                    float _1718 = mad(_1710, _1351, mad(_1700, _1249, (_1702 || (_1319 == 0.0f)) ? 0.0f : _1701));
                    float _1719 = mad(_1710, _1343, mad(_1700, _1241, (_1702 || (_1311 == 0.0f)) ? 0.0f : _1706));
                    float _1720 = mad(_1710, _1335, mad(_1700, _1233, (_1702 || (_1303 == 0.0f)) ? 0.0f : _1711));
                    precise float _1723 = (-0.0f) - _1281;
                    float _1724 = mad(_1723, _1719, mad(_1273, _1718, 1.0f));
                    precise float _1725 = 4.0f * _1719;
                    precise float _1729 = _1724 * _1724;
                    precise float _1734 = sqrt(mad(_1725, _1498, _1729)) - _1724;
                    precise float _1735 = _1734 * _1510;
                    float _1739 = ((_1734 == 0.0f) || (_1510 == 0.0f)) ? 0.0f : _1735;
                    precise float _1742 = _1739 * _1739;
                    precise float _1745 = 1.0f / mad(_1739, _1281, 1.0f);
                    precise float _1746 = _1718 * _1745;
                    float _1750 = ((_1718 == 0.0f) || (_1745 == 0.0f)) ? 0.0f : _1746;
                    precise float _1753 = 1.0f / mad(_1750, _1265, mad(_1739, _1290, 1.0f));
                    precise float _1754 = _1720 * _1753;
                    float _1758 = ((_1720 == 0.0f) || (_1753 == 0.0f)) ? 0.0f : _1754;
                    precise float _1761 = (-0.0f) - sqrt(mad(_1758, _1758, mad(_1750, _1750, _1742)));
                    float _1763 = saturate(mad(_1327, _1761, _1327));
                    float _1765 = saturate(mad(_1257, _1761, _1257));
                    float _1767 = saturate(mad(_1359, _1761, _1359));
                    precise float _1768 = _1765 * _1763;
                    float _1772 = ((_1765 == 0.0f) || (_1763 == 0.0f)) ? 0.0f : _1768;
                    precise float _1774 = _1772 * _1767;
                    float _1778 = ((_1772 == 0.0f) || (_1767 == 0.0f)) ? 0.0f : _1774;
                    _1784 = asuint(_1778);
                    _1785 = asuint(_1772);
                    _1786 = uint(0.0f < _1778);
                    _1787 = asuint(_1720);
                    _1788 = 0u;
                }
                else
                {
                    _1784 = _1666;
                    _1785 = _1637;
                    _1786 = _1631;
                    _1787 = _1657;
                    _1788 = _1593;
                }
                uint _1894;
                uint _1895;
                if (_562)
                {
                    _1894 = _1786;
                    _1895 = _1788;
                }
                else
                {
                    precise float _1790 = asfloat(_1786) - _1375;
                    precise float _1792 = asfloat(_1787) - _1367;
                    precise float _1794 = asfloat(_1785) - _1383;
                    float _1795 = asfloat(_1784);
                    precise float _1796 = _1795 + _1481;
                    precise float _1797 = _1790 * _820;
                    bool _1798 = _1790 == 0.0f;
                    precise float _1801 = _1790 * _799;
                    precise float _1804 = _1790 * _1016;
                    float _1810 = mad(_1794, _827, mad(_1792, _812, (_1798 || _851) ? 0.0f : _1797));
                    uint _1811 = asuint(_1810);
                    bool _1816 = abs(_1810) <= _1796;
                    precise float _1817 = _1795 + _1463;
                    precise float _1820 = _1795 + _1486;
                    float _1823 = abs(mad(_1794, _804, mad(_1792, _796, (_1798 || _839) ? 0.0f : _1801)));
                    float _1826 = abs(mad(_1794, _1070, mad(_1792, _1020, (_1798 || _1041) ? 0.0f : _1804)));
                    uint _1835 = uint(_1816 && (_1823 <= _1817) && (_1826 <= _1820));
                    uint _3673;
                    uint _3674;
                    if (_564 ? (_1488 ? (_1489 ? (_1490 ? (!_1491) : true) : true) : true) : true)
                    {
                        _3673 = _1835;
                        _3674 = 0u;
                    }
                    else
                    {
                        precise float _1841 = _1481 - _1795;
                        precise float _1842 = _1841 - _1509;
                        uint _1884;
                        if (abs(_1810) <= max_zero(_1842))
                        {
                            precise float _1850 = _1463 - _1795;
                            precise float _1851 = _1850 - _1504;
                            bool _1857 = _1823 <= max_zero(_1851);
                            precise float _1858 = _1486 - _1795;
                            precise float _1862 = _1858 - _1515;
                            uint _1864 = _1857 ? asuint(_1862) : _1784;
                            _1884 = (_1857 && (_1826 <= max_zero(asfloat(_1864)))) ? 4294967295u : 0u;
                        }
                        else
                        {
                            _1884 = 0u;
                        }
                        _3673 = _1835;
                        _3674 = uint(_1884 != 0u);
                    }
                    _1894 = _3673;
                    _1895 = _3674;
                }
                if (0u != _1894)
                {
                    uint _1899 = (_1516 << 2u) + (_1516 << 1u);
                    uint _1901 = 1u << (_1516 & 31u);
                    uint _1913 = slot_b60;
                    or_tex3d(_1913, uint3(_1917, _57, _1899 + _574), _576);
                    or_tex3d(_1913, uint3(_1917, _57, 5u + _1899), _1484);
                    or_tex2d(slot_b80, uint2(_1917, _57), _1901);
                    if (0u != _1895)
                    {
                        or_tex2d(slot_b40, uint2(_1917, _57), _1901);
                    }
                }
                if (_1517 > _313)
                {
                    break;
                }
                else
                {
                    _1516 = _1517;
                    continue;
                }
            }
        }
    }
}

void main(SPIRV_Cross_Input stage_input)
{
    gl_FragCoord = stage_input.gl_FragCoord;
    gl_FragCoord.w = 1.0 / gl_FragCoord.w;
    TEXCOORD_3 = stage_input.TEXCOORD_3;
    frag_main();
}
