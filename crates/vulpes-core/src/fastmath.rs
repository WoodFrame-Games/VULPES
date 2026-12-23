//! Fast scalar math for hot elementwise loops (softmax, SiLU, attention).
//! Polynomial `exp` avoids the libm call in per-element loops; accuracy is
//! ~1e-6 relative, far tighter than training tolerances.

/// `exp(x)` for f32: range reduction `x = n*ln2 + r`, degree-6 Taylor on
/// `|r| <= ln2/2` (max relative error ~1e-7 from the polynomial; ~1e-6 from
/// the split-ln2 reduction), then exact `2^n` scaling by exponent bits.
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    // Beyond these bounds f32::exp is 0 (subnormal) or +inf.
    let xc = x.max(-103.0).min(89.0);
    const LOG2E: f32 = 1.4426950408889634;
    const MAGIC: f32 = 12582912.0; // 1.5 * 2^23: rounds to nearest integer
    const LN2_HI: f32 = 0.693145751953125; // exact in f32 (trailing zero mantissa bits)
    const LN2_LO: f32 = 1.428606765330187e-6;
    let t = xc * LOG2E;
    let n = (t + MAGIC) - MAGIC;
    let r = (xc - n * LN2_HI) - n * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let ni = n as i32;
    if ni > 127 {
        return f32::INFINITY;
    }
    if ni < -126 {
        return 0.0;
    }
    let scale = f32::from_bits(((ni + 127) as u32) << 23);
    p * scale
}

#[cfg(test)]
mod tests {
    use super::fast_exp;

    #[test]
    fn matches_libm_exp() {
        let mut worst = 0.0f32;
        let mut x = -100.0f32;
        while x <= 88.0 {
            let a = fast_exp(x);
            let b = x.exp();
            let rel = (a - b).abs() / b.max(1e-30);
            if rel > worst {
                worst = rel;
            }
            x += 0.013;
        }
        assert!(worst < 1e-5, "worst relative error {}", worst);
    }

    #[test]
    fn edge_values() {
        assert_eq!(fast_exp(0.0), 1.0);
        assert!((fast_exp(1.0) - std::f32::consts::E).abs() < 1e-6);
        assert_eq!(fast_exp(-200.0), 0.0);
        assert_eq!(fast_exp(200.0), f32::INFINITY);
        assert!(fast_exp(-50.0) > 0.0 && fast_exp(-50.0) < 1e-21);
    }
}
