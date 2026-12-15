//! Root signatures of the layer's own shaders, from the text they name.
//!
//! Ported from `tyr0nsur/Darner@a3d0109736` (GPL-3.0-or-later).
//!
//! Shaders compiled at run time (`crate::host::compile`) can carry their root
//! signature as HLSL, `#define RS "..."` with `[RootSignature(RS)]`, and the
//! root signature is made from the compiled code. Microsoft's compiler puts it
//! in the code (its `RTS0` part). Wine's `D3DCompile` (vkd3d-shader) compiles
//! the shader and leaves the root signature out, so under Proton making it
//! from the code fails (`0x80004005`) and each such pass is missing.
//!
//! [`make`] takes the code's own root signature where the code has one, as
//! before, and otherwise reads the source's `RS` text ([`parse`]) and builds
//! the same root signature in code, serialized as version 1.0 (whose
//! descriptors and data are all volatile, which every flag the text may give
//! only narrows). It reads the part of the grammar these shaders use:
//! `RootConstants`, root `CBV`/`SRV`/`UAV`, `DescriptorTable` of `CBV`/`SRV`/`UAV`
//! ranges and `StaticSampler` with a filter and address modes; anything else is
//! an error naming it.

use windows::Win32::Graphics::Direct3D12::*;

/// The root signature for `code`, compiled from `source`: the one in the
/// code, else the one `source`'s `#define RS "..."` describes.
pub(crate) fn make(
    device: &ID3D12Device,
    source: &str,
    code: &[u8],
) -> windows::core::Result<ID3D12RootSignature> {
    if has_root_signature(code) {
        // SAFETY: compiled code that holds a serialized root signature.
        return unsafe { device.CreateRootSignature(0, code) };
    }
    let text =
        text_in(source).ok_or_else(|| error("no #define RS \"...\" in the shader's source"))?;
    let parsed = parse(text).map_err(|e| error(&e))?;
    parsed.create(device)
}

fn error(message: &str) -> windows::core::Error {
    windows::core::Error::new(
        windows::Win32::Foundation::E_INVALIDARG,
        format!("root signature: {message}"),
    )
}

/// Whether the DXBC container `code` has a root signature part (`RTS0`).
fn has_root_signature(code: &[u8]) -> bool {
    let word = |at: usize| {
        code.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if code.get(0..4) != Some(b"DXBC") {
        return false;
    }
    let Some(parts) = word(28) else { return false };
    (0..parts as usize).any(|i| {
        word(32 + 4 * i).is_some_and(|at| code.get(at as usize..at as usize + 4) == Some(b"RTS0"))
    })
}

/// The text of the first `#define RS "..."` line of `source`.
fn text_in(source: &str) -> Option<&str> {
    source.lines().find_map(|line| {
        let rest = line
            .trim_start()
            .strip_prefix("#define")?
            .trim_start()
            .strip_prefix("RS")?;
        let rest = rest.trim_start().strip_prefix('"')?;
        Some(&rest[..rest.find('"')?])
    })
}

/// One root parameter of the text.
#[derive(Debug, PartialEq)]
enum Param {
    Constants {
        register: u32,
        space: u32,
        count: u32,
        visibility: D3D12_SHADER_VISIBILITY,
    },
    Descriptor {
        kind: D3D12_ROOT_PARAMETER_TYPE,
        register: u32,
        space: u32,
        visibility: D3D12_SHADER_VISIBILITY,
    },
    Table {
        ranges: Vec<D3D12_DESCRIPTOR_RANGE>,
        visibility: D3D12_SHADER_VISIBILITY,
    },
}

/// A root signature as its text gives it.
#[derive(Debug, PartialEq)]
pub(crate) struct Parsed {
    params: Vec<Param>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
}

impl Parsed {
    fn create(&self, device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        let params: Vec<D3D12_ROOT_PARAMETER> = self
            .params
            .iter()
            .map(|p| match p {
                Param::Constants {
                    register,
                    space,
                    count,
                    visibility,
                } => D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: *register,
                            RegisterSpace: *space,
                            Num32BitValues: *count,
                        },
                    },
                    ShaderVisibility: *visibility,
                },
                Param::Descriptor {
                    kind,
                    register,
                    space,
                    visibility,
                } => D3D12_ROOT_PARAMETER {
                    ParameterType: *kind,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: *register,
                            RegisterSpace: *space,
                        },
                    },
                    ShaderVisibility: *visibility,
                },
                Param::Table { ranges, visibility } => D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: ranges.len() as u32,
                            pDescriptorRanges: ranges.as_ptr(),
                        },
                    },
                    ShaderVisibility: *visibility,
                },
            })
            .collect();
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: self.samplers.len() as u32,
            pStaticSamplers: if self.samplers.is_empty() {
                std::ptr::null()
            } else {
                self.samplers.as_ptr()
            },
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: `desc` points at `params`, whose tables point at `self`'s
        // ranges, and at `self`'s samplers, all alive through both calls; the
        // blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device.CreateRootSignature(0, bytes)
        }
    }
}

/// A call of the text: `name(arguments)`, the arguments split at the commas
/// outside parentheses.
struct Call<'a> {
    name: &'a str,
    args: Vec<&'a str>,
}

/// Splits `text` at the commas outside parentheses, each piece trimmed.
fn split(text: &str) -> Result<Vec<&str>, String> {
    let (mut depth, mut from, mut out) = (0i32, 0, Vec::new());
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(text[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
        if depth < 0 {
            return Err(format!("a ')' too many in {text:?}"));
        }
    }
    if depth != 0 {
        return Err(format!("a ')' missing in {text:?}"));
    }
    let last = text[from..].trim();
    if !last.is_empty() || !out.is_empty() {
        out.push(last);
    }
    if out.iter().any(|p| p.is_empty()) {
        return Err(format!("an empty part in {text:?}"));
    }
    Ok(out)
}

fn call(text: &str) -> Result<Call<'_>, String> {
    let open = text
        .find('(')
        .ok_or_else(|| format!("{text:?} is not name(...)"))?;
    let inner = text[open + 1..]
        .strip_suffix(')')
        .ok_or_else(|| format!("{text:?} does not end in ')'"))?;
    Ok(Call {
        name: text[..open].trim(),
        args: split(inner)?,
    })
}

/// A register such as `t3`: its letter and number.
fn register(text: &str) -> Option<(char, u32)> {
    let mut chars = text.chars();
    let letter = chars.next()?.to_ascii_lowercase();
    Some((letter, chars.as_str().parse().ok()?))
}

fn number(key: &str, value: &str) -> Result<u32, String> {
    value
        .parse()
        .map_err(|_| format!("{key}={value} is not a number"))
}

fn visibility(value: &str) -> Result<D3D12_SHADER_VISIBILITY, String> {
    Ok(match value {
        "SHADER_VISIBILITY_ALL" => D3D12_SHADER_VISIBILITY_ALL,
        "SHADER_VISIBILITY_VERTEX" => D3D12_SHADER_VISIBILITY_VERTEX,
        "SHADER_VISIBILITY_HULL" => D3D12_SHADER_VISIBILITY_HULL,
        "SHADER_VISIBILITY_DOMAIN" => D3D12_SHADER_VISIBILITY_DOMAIN,
        "SHADER_VISIBILITY_GEOMETRY" => D3D12_SHADER_VISIBILITY_GEOMETRY,
        "SHADER_VISIBILITY_PIXEL" => D3D12_SHADER_VISIBILITY_PIXEL,
        _ => return Err(format!("visibility {value} is not read")),
    })
}

/// The `key=value` arguments after the register, each handed to `take`.
fn options<'a>(
    args: &[&'a str],
    mut take: impl FnMut(&str, &'a str) -> Result<(), String>,
) -> Result<(), String> {
    for arg in args {
        let (key, value) = arg
            .split_once('=')
            .ok_or_else(|| format!("{arg:?} is not key=value"))?;
        take(key.trim(), value.trim())?;
    }
    Ok(())
}

/// The register a call names first, which must have `letter`.
fn first_register(call: &Call, letter: char) -> Result<u32, String> {
    match call.args.first().and_then(|a| register(a)) {
        Some((l, n)) if l == letter => Ok(n),
        _ => Err(format!("{} wants a {letter} register first", call.name)),
    }
}

/// What a root descriptor or a table's range of `name` is, and its register letter.
fn kind_of(name: &str) -> Option<(D3D12_ROOT_PARAMETER_TYPE, D3D12_DESCRIPTOR_RANGE_TYPE, char)> {
    Some(match name {
        "CBV" => (
            D3D12_ROOT_PARAMETER_TYPE_CBV,
            D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
            'b',
        ),
        "SRV" => (
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            't',
        ),
        "UAV" => (
            D3D12_ROOT_PARAMETER_TYPE_UAV,
            D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            'u',
        ),
        _ => return None,
    })
}

fn range(text: &str) -> Result<D3D12_DESCRIPTOR_RANGE, String> {
    let c = call(text)?;
    let (_, kind, letter) =
        kind_of(c.name).ok_or_else(|| format!("table range {} is not read", c.name))?;
    let mut r = D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: first_register(&c, letter)?,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    options(&c.args[1..], |key, value| {
        match key {
            "numDescriptors" => r.NumDescriptors = number(key, value)?,
            "space" => r.RegisterSpace = number(key, value)?,
            "offset" if value == "DESCRIPTOR_RANGE_OFFSET_APPEND" => {}
            "offset" => r.OffsetInDescriptorsFromTableStart = number(key, value)?,
            // Version 1.0 has every descriptor and its data volatile.
            "flags" => {}
            _ => return Err(format!("{key} of a table range is not read")),
        }
        Ok(())
    })?;
    Ok(r)
}

fn filter(value: &str) -> Result<D3D12_FILTER, String> {
    Ok(match value {
        "FILTER_MIN_MAG_MIP_POINT" => D3D12_FILTER_MIN_MAG_MIP_POINT,
        "FILTER_MIN_MAG_MIP_LINEAR" => D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        "FILTER_MIN_MAG_LINEAR_MIP_POINT" => D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
        "FILTER_ANISOTROPIC" => D3D12_FILTER_ANISOTROPIC,
        _ => return Err(format!("filter {value} is not read")),
    })
}

fn address(value: &str) -> Result<D3D12_TEXTURE_ADDRESS_MODE, String> {
    Ok(match value {
        "TEXTURE_ADDRESS_WRAP" => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        "TEXTURE_ADDRESS_MIRROR" => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        "TEXTURE_ADDRESS_CLAMP" => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        "TEXTURE_ADDRESS_BORDER" => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        "TEXTURE_ADDRESS_MIRROR_ONCE" => D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        _ => return Err(format!("address mode {value} is not read")),
    })
}

/// A static sampler with HLSL's defaults for what the text leaves out.
fn sampler(c: &Call) -> Result<D3D12_STATIC_SAMPLER_DESC, String> {
    let mut s = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_ANISOTROPIC,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        MipLODBias: 0.0,
        MaxAnisotropy: 16,
        ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ShaderRegister: first_register(c, 's')?,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    options(&c.args[1..], |key, value| {
        match key {
            "filter" => s.Filter = filter(value)?,
            "addressU" => s.AddressU = address(value)?,
            "addressV" => s.AddressV = address(value)?,
            "addressW" => s.AddressW = address(value)?,
            "space" => s.RegisterSpace = number(key, value)?,
            "visibility" => s.ShaderVisibility = visibility(value)?,
            _ => return Err(format!("{key} of a static sampler is not read")),
        }
        Ok(())
    })?;
    Ok(s)
}

/// Reads a root signature's text (what `#define RS` gives).
pub(crate) fn parse(text: &str) -> Result<Parsed, String> {
    let mut parsed = Parsed {
        params: Vec::new(),
        samplers: Vec::new(),
    };
    for part in split(text)? {
        let c = call(part)?;
        match c.name {
            "RootConstants" => {
                let (mut count, mut reg, mut space, mut vis) =
                    (None, None, 0, D3D12_SHADER_VISIBILITY_ALL);
                for arg in &c.args {
                    match arg.split_once('=') {
                        None => match register(arg) {
                            Some(('b', n)) => reg = Some(n),
                            _ => return Err(format!("RootConstants: {arg:?} is not a b register")),
                        },
                        Some((key, value)) => match key.trim() {
                            "num32BitConstants" => count = Some(number(key, value.trim())?),
                            "space" => space = number(key, value.trim())?,
                            "visibility" => vis = visibility(value.trim())?,
                            other => return Err(format!("{other} of RootConstants is not read")),
                        },
                    }
                }
                let (Some(count), Some(register)) = (count, reg) else {
                    return Err("RootConstants wants num32BitConstants and a b register".into());
                };
                parsed.params.push(Param::Constants {
                    register,
                    space,
                    count,
                    visibility: vis,
                });
            }
            "DescriptorTable" => {
                let mut ranges = Vec::new();
                let mut vis = D3D12_SHADER_VISIBILITY_ALL;
                for arg in &c.args {
                    match arg.split_once('=') {
                        Some((key, value)) if key.trim() == "visibility" => {
                            vis = visibility(value.trim())?
                        }
                        Some(_) if !arg.contains('(') => {
                            return Err(format!("{arg} of DescriptorTable is not read"));
                        }
                        _ => ranges.push(range(arg)?),
                    }
                }
                if ranges.is_empty() {
                    return Err("an empty DescriptorTable".into());
                }
                parsed.params.push(Param::Table {
                    ranges,
                    visibility: vis,
                });
            }
            "StaticSampler" => parsed.samplers.push(sampler(&c)?),
            name => {
                let (kind, _, letter) =
                    kind_of(name).ok_or_else(|| format!("{name} is not read"))?;
                let register = first_register(&c, letter)?;
                let (mut space, mut vis) = (0, D3D12_SHADER_VISIBILITY_ALL);
                options(&c.args[1..], |key, value| {
                    match key {
                        "space" => space = number(key, value)?,
                        "visibility" => vis = visibility(value)?,
                        // Version 1.0 has the data volatile.
                        "flags" => {}
                        _ => return Err(format!("{key} of a root {name} is not read")),
                    }
                    Ok(())
                })?;
                parsed.params.push(Param::Descriptor {
                    kind,
                    register,
                    space,
                    visibility: vis,
                });
            }
        }
    }
    Ok(parsed)
}

/// Tests' check of a shader source: its `RS` text is read, and on a D3D12
/// device (where one can be made) the root signature [`make`] gives for the
/// code compiled here takes a pipeline of each program.
#[cfg(test)]
pub(crate) mod check {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn device() -> Option<ID3D12Device> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        let made = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) };
        if made.is_err() {
            eprintln!("skipping the pipeline: no D3D12 device (the root signature text was read)");
        }
        device
    }

    fn read(source: &str) {
        let text = super::text_in(source).expect("a #define RS line");
        super::parse(text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
    }

    /// Compute programs compiled from `source`.
    pub(crate) fn compute(source: &str, programs: &[&[u8]]) {
        read(source);
        let Some(device) = device() else { return };
        for code in programs {
            let root = super::make(&device, source, code).expect("root signature");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer, alive through the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            // SAFETY: the description points at live code and root signature.
            let made: windows::core::Result<ID3D12PipelineState> =
                unsafe { device.CreateComputePipelineState(&desc) };
            made.expect("compute pipeline");
        }
    }

    /// A vertex and a pixel program compiled from `source`, drawing into
    /// `format`.
    pub(crate) fn graphics(source: &str, vs: &[u8], ps: &[u8], format: DXGI_FORMAT) {
        read(source);
        let Some(device) = device() else { return };
        let root = super::make(&device, source, ps).expect("root signature");
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer, alive through the call.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr().cast(),
                BytecodeLength: vs.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.as_ptr().cast(),
                BytecodeLength: ps.len(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
            D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        desc.RTVFormats[0] = format;
        // SAFETY: the description points at live code and root signature.
        let made: windows::core::Result<ID3D12PipelineState> =
            unsafe { device.CreateGraphicsPipelineState(&desc) };
        made.expect("graphics pipeline");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_define_line_is_found() {
        let source = "cbuffer X : register(b0) { uint a; };\n  #define RS \"RootConstants(num32BitConstants=1, b0)\"\n#define RS2 \"x\"";
        assert_eq!(
            text_in(source),
            Some("RootConstants(num32BitConstants=1, b0)")
        );
        assert_eq!(text_in("#define RSX \"a\""), None);
        assert_eq!(text_in("no define"), None);
    }

    #[test]
    fn constants_root_views_and_tables_are_read_in_order() {
        let p = parse(
            "RootConstants(num32BitConstants=14, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), \
             DescriptorTable(SRV(t1, numDescriptors=6), UAV(u0, numDescriptors=3)), SRV(t7), UAV(u1), CBV(b2, space=1)",
        )
        .unwrap();
        let all = D3D12_SHADER_VISIBILITY_ALL;
        let range = |kind, base, n| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: n,
            BaseShaderRegister: base,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        assert_eq!(
            p.params,
            vec![
                Param::Constants {
                    register: 0,
                    space: 0,
                    count: 14,
                    visibility: all
                },
                Param::Table {
                    ranges: vec![range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, 1)],
                    visibility: all
                },
                Param::Table {
                    ranges: vec![
                        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6),
                        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0, 3)
                    ],
                    visibility: all,
                },
                Param::Descriptor {
                    kind: D3D12_ROOT_PARAMETER_TYPE_SRV,
                    register: 7,
                    space: 0,
                    visibility: all
                },
                Param::Descriptor {
                    kind: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    register: 1,
                    space: 0,
                    visibility: all
                },
                Param::Descriptor {
                    kind: D3D12_ROOT_PARAMETER_TYPE_CBV,
                    register: 2,
                    space: 1,
                    visibility: all
                },
            ]
        );
        assert!(p.samplers.is_empty());
    }

    #[test]
    fn a_static_sampler_takes_hlsl_defaults_for_what_is_not_given() {
        let p = parse(
            "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)",
        )
        .unwrap();
        let s = p.samplers[0];
        assert_eq!(
            (s.Filter, s.AddressU, s.AddressV),
            (
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP
            )
        );
        assert_eq!(
            (s.AddressW, s.MaxAnisotropy, s.ComparisonFunc),
            (
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                16,
                D3D12_COMPARISON_FUNC_LESS_EQUAL
            )
        );
        assert_eq!((s.ShaderRegister, s.MaxLOD), (0, f32::MAX));
        assert!(p.params.is_empty());
    }

    #[test]
    fn what_is_not_read_is_an_error_naming_it() {
        let wrong = [
            ("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)", "RootFlags"),
            ("RootConstants(b0)", "num32BitConstants"),
            ("SRV(u0)", "t register"),
            ("DescriptorTable(Sampler(s0))", "Sampler"),
            (
                "StaticSampler(s0, filter=FILTER_COMPARISON_MIN_MAG_MIP_LINEAR)",
                "FILTER_COMPARISON",
            ),
            ("SRV(t0", "missing"),
            ("SRV(t0)), UAV(u0)", "too many"),
            ("SRV(t0),, UAV(u0)", "empty"),
        ];
        for (text, named) in wrong {
            let e = parse(text).unwrap_err();
            assert!(e.contains(named), "{text}: {e}");
        }
    }

    #[test]
    fn the_root_signature_part_is_found_among_the_containers_parts() {
        // DXBC, 16 bytes of hash, version, size, 2 parts at 40 and 48.
        let mut code = b"DXBC".to_vec();
        code.extend([0; 16]);
        code.extend(1u32.to_le_bytes());
        code.extend(56u32.to_le_bytes());
        code.extend(2u32.to_le_bytes());
        code.extend(40u32.to_le_bytes());
        code.extend(48u32.to_le_bytes());
        code.extend(b"SHEX");
        code.extend(0u32.to_le_bytes());
        code.extend(b"RTS0");
        code.extend(0u32.to_le_bytes());
        assert!(has_root_signature(&code));
        code[48..52].copy_from_slice(b"STAT");
        assert!(!has_root_signature(&code));
        assert!(!has_root_signature(b"DXBC"));
        assert!(!has_root_signature(b""));
    }
}
