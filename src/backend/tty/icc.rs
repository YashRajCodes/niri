//! SDR matrix/shaper display profiles using the CRTC color pipeline.
use anyhow::{ensure, Result};
use glam::{DMat3, DVec3};
use lcms2::{ColorSpaceSignature, Profile, ProfileClassSignature, Tag, TagSignature::*};

pub(super) struct Transform {
    pub degamma: Vec<[u16; 4]>,
    pub matrix: [u64; 9],
    pub gamma: Vec<[u16; 4]>,
}

fn colorants(profile: &Profile) -> Result<DMat3> {
    let column = |tag| {
        let Tag::CIEXYZ(xyz) = profile.read_tag(tag) else {
            anyhow::bail!("missing ICC colorant {tag:?}");
        };
        Ok(DVec3::new(xyz.X, xyz.Y, xyz.Z))
    };
    Ok(DMat3::from_cols(
        column(RedColorantTag)?,
        column(GreenColorantTag)?,
        column(BlueColorantTag)?,
    ))
}

fn sample(x: f32) -> u16 {
    (x.clamp(0., 1.) * 65535.).round() as u16
}

impl Transform {
    pub fn new(profile: &Profile, input: usize, output: usize) -> Result<Self> {
        ensure!(
            (2..=65536).contains(&input) && (2..=65536).contains(&output),
            "invalid LUT sizes"
        );
        ensure!(
            profile.device_class() == ProfileClassSignature::DisplayClass
                && profile.color_space() == ColorSpaceSignature::RgbData
                && profile.is_matrix_shaper(),
            "expected an RGB matrix/shaper display profile"
        );
        ensure!(
            ![AToB0Tag, AToB1Tag, AToB2Tag, BToA0Tag, BToA1Tag, BToA2Tag]
                .iter()
                .any(|&tag| profile.has_tag(tag)),
            "ICC LUT profiles are unsupported"
        );
        let srgb = Profile::new_srgb();
        let dest = colorants(profile)?;
        ensure!(dest.determinant().abs() > 1e-8, "singular ICC matrix");
        // Both sets of colorants are already adapted to the D50 PCS.
        let rows = (dest.inverse() * colorants(&srgb)?)
            .transpose()
            .to_cols_array();
        ensure!(
            rows.iter().all(|v| v.abs() < 2147483648.),
            "invalid ICC matrix"
        );
        // DRM CTM uses row-major sign-magnitude S31.32.
        let matrix = rows.map(|x| {
            ((x.abs() * 4294967296.).round() as u64) | ((x.is_sign_negative() as u64) << 63)
        });
        let Tag::ToneCurve(decode) = srgb.read_tag(RedTRCTag) else {
            anyhow::bail!("missing sRGB curve");
        };
        let degamma = (0..input)
            .map(|i| {
                let y = sample(decode.eval(i as f32 / (input - 1) as f32));
                [y, y, y, 0]
            })
            .collect();
        let calibration = match profile.read_tag(VcgtTag) {
            Tag::VcgtCurves(c) => Some(c),
            _ if profile.has_tag(VcgtTag) => anyhow::bail!("invalid ICC calibration"),
            _ => None,
        };
        let mut gamma = vec![[0; 4]; output];
        for (ch, tag) in [RedTRCTag, GreenTRCTag, BlueTRCTag].into_iter().enumerate() {
            let Tag::ToneCurve(curve) = profile.read_tag(tag) else {
                anyhow::bail!("missing ICC curve {tag:?}");
            };
            ensure!(
                curve.is_monotonic() && curve.eval(0f32) < curve.eval(1f32),
                "invalid ICC tone curve"
            );
            let encode = curve.reversed_samples(4096);
            for (i, entry) in gamma.iter_mut().enumerate() {
                let mut y = encode.eval(i as f32 / (output - 1) as f32);
                if let Some(c) = calibration {
                    y = c[ch].eval(y);
                }
                entry[ch] = sample(y);
            }
        }
        Ok(Self {
            degamma,
            matrix,
            gamma,
        })
    }
}

pub(super) fn compose(base: &[[u16; 4]], ramp: Option<&[u16]>) -> Result<Vec<[u16; 4]>> {
    let Some(ramp) = ramp else {
        return Ok(base.to_vec());
    };
    let n = base.len();
    ensure!(ramp.len() == 3 * n, "wrong gamma length");
    let mut result = base.to_vec();
    for entry in &mut result {
        for ch in 0..3 {
            let x = entry[ch] as f64 * (n - 1) as f64 / 65535.;
            let i = (x as usize).min(n - 2);
            let a = ramp[ch * n + i] as f64;
            let b = ramp[ch * n + i + 1] as f64;
            entry[ch] = (a + (b - a) * (x - i as f64)).round() as u16;
        }
    }
    Ok(result)
}

// A 256-entry LUT selects amdgpu's legacy mode. The driver decodes sRGB
// before the CTM and encodes it again before applying this table.
pub(super) fn amd_legacy_gamma(linear: &[[u16; 4]]) -> Vec<[u16; 4]> {
    (0..256)
        .map(|i| {
            let x = i as f64 / 255.;
            let y = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
            let pos = y * (linear.len() - 1) as f64;
            let j = (pos as usize).min(linear.len() - 2);
            let f = pos - j as f64;
            std::array::from_fn(|ch| {
                ((1. - f) * linear[j][ch] as f64 + f * linear[j + 1][ch] as f64).round() as u16
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lcms2::{Intent, PixelFormat};

    #[test]
    fn compose_client_gamma() {
        let base = [[100, 200, 300, 0], [65535, 65535, 65535, 0]];
        assert_eq!(compose(&base, None).unwrap(), base);
        assert_eq!(
            compose(&base, Some(&[0, 65535, 0, 32768, 0, 0])).unwrap(),
            [[100, 100, 0, 0], [65535, 32768, 0, 0]]
        );
        assert!(compose(&base, Some(&[0])).is_err());
    }

    #[test]
    fn compare_with_lcms() {
        let profile = std::env::var_os("NIRI_TEST_ICC")
            .map(|p| Profile::new_file(p).unwrap())
            .unwrap_or_else(Profile::new_srgb);
        let t = Transform::new(&profile, 4096, 4096).unwrap();
        let reference = lcms2::Transform::<[u16; 3], [u16; 3]>::new(
            &Profile::new_srgb(),
            PixelFormat::RGB_16,
            &profile,
            PixelFormat::RGB_16,
            Intent::RelativeColorimetric,
        )
        .unwrap();
        let lookup = |table: &[[u16; 4]], ch: usize, x: f64| {
            let pos = x.clamp(0., 1.) * (table.len() - 1) as f64;
            let i = (pos as usize).min(table.len() - 2);
            let f = pos - i as f64;
            ((1. - f) * table[i][ch] as f64 + f * table[i + 1][ch] as f64) / 65535.
        };
        let matrix = t.matrix.map(|v| {
            (v & (u64::MAX >> 1)) as f64 / 4294967296. * if v >> 63 == 0 { 1. } else { -1. }
        });
        let legacy = amd_legacy_gamma(&t.gamma);
        assert_eq!(legacy.len(), 256);
        let mut legacy_worst = 0f64;
        let mut worst = 0f64;
        for i in 0..17usize.pow(3) {
            let rgb = [i % 17, i / 17 % 17, i / 289].map(|x| (x * 65535 / 16) as u16);
            let mut out = [[0; 3]];
            reference.transform_pixels(&[rgb], &mut out);
            for ch in 0..3 {
                let x = (0..3)
                    .map(|j| matrix[ch * 3 + j] * lookup(&t.degamma, j, rgb[j] as f64 / 65535.))
                    .sum();
                let y = lookup(&t.gamma, ch, x);
                let encoded = if x <= 0.0031308 {
                    12.92 * x
                } else {
                    1.055 * x.powf(1. / 2.4) - 0.055
                };
                let approx = lookup(&legacy, ch, encoded);
                legacy_worst = legacy_worst.max((approx * 65535. - out[0][ch] as f64).abs() / 257.);
                worst = worst.max((y * 65535. - out[0][ch] as f64).abs() / 257.);
            }
        }
        eprintln!("maximum difference in 8-bit levels: {worst}");
        eprintln!("AMD legacy maximum difference in 8-bit levels: {legacy_worst}");
        assert!(legacy_worst < 1.);
        assert!(worst < 1.);
    }
}
