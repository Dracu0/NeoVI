// A ray as a query may be given it. One whose origin or direction is no number, infinite or past 1e10, or
// whose direction goes nowhere, divides by zero or by infinity at every box and can send a card through a whole
// structure: it becomes one of no length, which meets nothing. (The translator's own queries are not traced
// for such a ray: `crates/larp-shader/src/emit/rayquery.rs`.)
// Adapted from ka1qux/clancy-larp 34c733f0cb (GPL-3.0-or-later).
#ifndef RAY_SAFE_HLSLI
#define RAY_SAFE_HLSLI
RayDesc ray_safe(RayDesc ray)
{
    const bool there = all(abs(ray.Origin) < 1e10f) && !any(isnan(ray.Origin));
    const bool goes = all(abs(ray.Direction) < 1e10f) && !any(isnan(ray.Direction)) && any(abs(ray.Direction) > 1e-20f);
    if (!(there && goes))
    {
        ray.Origin = float3(0.0f, 0.0f, 0.0f);
        ray.TMin = 0.0f;
        ray.Direction = float3(0.0f, 0.0f, 1.0f);
        ray.TMax = 0.0f;
    }
    return ray;
}
#endif
