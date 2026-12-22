// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Drawing blurred, rounded rectangles.
//!
//! Implementation is adapted from: <https://git.sr.ht/~raph/blurrr/tree/master/src/distfield.rs>.

use crate::fine::{NumericVec, PosExt, ShaderResultF32};
use crate::kurbo::{Point, Vec2};
use fearless_simd_macros::simd;
use vello_common::encode::{EncodedBlurredCorner, EncodedBlurredRoundedRectangle};
use vello_common::fearless_simd::{Simd, SimdBase, SimdFloat, f32x8, mask32x8, u8x16};

#[cfg(not(feature = "std"))]
use vello_common::kurbo::common::FloatFuncs as _;

#[derive(Debug)]
pub(crate) struct BlurredRoundedRectFiller<S: Simd> {
    r: f32x8<S>,
    g: f32x8<S>,
    b: f32x8<S>,
    a: f32x8<S>,
    invert: bool,
    alpha_calculator: AlphaCalculator<S>,
}

impl<S: Simd> BlurredRoundedRectFiller<S> {
    #[simd]
    pub(crate) fn new(
        simd: S,
        rect: &EncodedBlurredRoundedRectangle,
        start_x: f64,
        start_y: f64,
    ) -> Self {
        let start_pos = rect.transform * Point::new(start_x, start_y);
        let color_components = rect.color.as_premul_f32().components;
        let r = f32x8::splat(simd, color_components[0]);
        let g = f32x8::splat(simd, color_components[1]);
        let b = f32x8::splat(simd, color_components[2]);
        let a = f32x8::splat(simd, color_components[3]);
        let simd_rect = SimdRoundedBlurredRect::new(simd, rect);
        let alpha_calculator =
            AlphaCalculator::new(start_pos, rect.x_advance, rect.y_advance, simd_rect, simd);

        Self {
            alpha_calculator,
            r,
            g,
            b,
            a,
            invert: rect.invert,
        }
    }
}

impl<S: Simd> Iterator for BlurredRoundedRectFiller<S> {
    type Item = ShaderResultF32<S>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let mut next = self.alpha_calculator.next().unwrap();
        if self.invert {
            next = f32x8::splat(next.simd, 1.0) - next;
        }
        let r = self.r * next;
        let g = self.g * next;
        let b = self.b * next;
        let a = self.a * next;

        Some(ShaderResultF32 { r, g, b, a })
    }
}

impl<S: Simd> crate::fine::Painter for BlurredRoundedRectFiller<S> {
    fn paint_u8(mut self, buf: &mut [u8]) {
        self.a.simd.vectorize(
            #[inline(always)]
            || {
                for chunk in buf.as_chunks_mut::<64>().0 {
                    let first = self.next().unwrap();
                    let simd = first.r.simd;
                    let second = self.next().unwrap();

                    let r = u8x16::from_f32(simd, simd.combine_f32x8(first.r, second.r));
                    let g = u8x16::from_f32(simd, simd.combine_f32x8(first.g, second.g));
                    let b = u8x16::from_f32(simd, simd.combine_f32x8(first.b, second.b));
                    let a = u8x16::from_f32(simd, simd.combine_f32x8(first.a, second.a));

                    simd.store_four_interleaved_u8x16(
                        [r, g, b, a],
                        (&mut chunk[..]).try_into().unwrap(),
                    );
                }
            },
        );
    }

    fn paint_f32(mut self, buf: &mut [f32]) {
        self.a.simd.vectorize(
            #[inline(always)]
            || {
                for chunk in buf.as_chunks_mut::<32>().0 {
                    let [c1, c2] = self.next().unwrap().get();
                    c1[0]
                        .simd
                        .store_four_interleaved_f32x4(c1, (&mut chunk[..16]).try_into().unwrap());
                    c2[0]
                        .simd
                        .store_four_interleaved_f32x4(c2, (&mut chunk[16..]).try_into().unwrap());
                }
            },
        );
    }
}

#[derive(Debug)]
struct AlphaCalculator<S: Simd> {
    cur_pos: Point,
    x_advance: Vec2,
    y_advance: Vec2,
    r: SimdRoundedBlurredRect<S>,
    simd: S,
}

impl<S: Simd> AlphaCalculator<S> {
    fn new(
        start_pos: Point,
        x_advance: Vec2,
        y_advance: Vec2,
        r: SimdRoundedBlurredRect<S>,
        simd: S,
    ) -> Self {
        Self {
            cur_pos: start_pos,
            x_advance,
            y_advance,
            r,
            simd,
        }
    }
}

impl<S: Simd> Iterator for AlphaCalculator<S> {
    type Item = f32x8<S>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let i = f32x8::splat_pos(
            self.simd,
            self.cur_pos.x as f32,
            self.x_advance.x as f32,
            self.y_advance.x as f32,
        );
        let j = f32x8::splat_pos(
            self.simd,
            self.cur_pos.y as f32,
            self.x_advance.y as f32,
            self.y_advance.y as f32,
        );
        let r = &self.r;

        let y = j - r.v1 * r.height;
        let x = i - r.v1 * r.width;
        let corner = r.corner(self.simd, x, y);

        // Equivalent to corner.r1 + y.abs() - (r.h * r.v1)
        let y0 = corner.r1 - r.h.mul_sub(r.v1, y.abs());
        let y1 = y0.max(r.v0);

        // Equivalent to corner.r1 + x.abs() - (r.w * r.v1)
        let x0 = corner.r1 - r.w.mul_sub(r.v1, x.abs());
        let x1 = x0.max(r.v0);
        let d_pos = p_norm_distance(self.simd, x1, y1, corner.exponent, corner.recip_exponent);
        let d_neg = x0.max(y0).min(r.v0);
        let d = d_pos + d_neg - corner.r1;
        let z = r.scale
            * (f32x8::compute_erf7(self.simd, r.recip_erf_scale * (r.min_edge + d))
                - f32x8::compute_erf7(self.simd, r.recip_erf_scale * d));

        self.cur_pos += 2.0 * self.x_advance;

        Some(z)
    }
}

#[derive(Debug)]
struct SimdRoundedBlurredRect<S: Simd> {
    /// The corner all quadrants use, unless `corners` is set.
    pub corner: SimdCorner<S>,
    /// The top-left, top-right, bottom-right and bottom-left corner.
    pub corners: Option<[SimdCorner<S>; 4]>,
    pub scale: f32x8<S>,
    pub recip_erf_scale: f32x8<S>,
    pub min_edge: f32x8<S>,
    pub w: f32x8<S>,
    pub h: f32x8<S>,
    pub width: f32x8<S>,
    pub height: f32x8<S>,
    pub v0: f32x8<S>,
    pub v1: f32x8<S>,
}

impl<S: Simd> SimdRoundedBlurredRect<S> {
    #[simd]
    fn new(s: S, encoded: &EncodedBlurredRoundedRectangle) -> Self {
        let h = f32x8::splat(s, encoded.h);
        let w = f32x8::splat(s, encoded.w);
        let width = f32x8::splat(s, encoded.width);
        let height = f32x8::splat(s, encoded.height);
        let corner = SimdCorner::new(
            s,
            EncodedBlurredCorner {
                exponent: encoded.exponent,
                recip_exponent: encoded.recip_exponent,
                r1: encoded.r1,
            },
        );
        let corners = encoded
            .corners
            .map(|corners| corners.map(|corner| SimdCorner::new(s, corner)));
        let scale = f32x8::splat(s, encoded.scale);
        let min_edge = f32x8::splat(s, encoded.min_edge);
        let recip_erf_scale = f32x8::splat(s, encoded.recip_erf_scale);
        let v0 = f32x8::splat(s, 0.0);
        let v1 = f32x8::splat(s, 0.5);

        Self {
            corner,
            corners,
            scale,
            recip_erf_scale,
            min_edge,
            w,
            v0,
            v1,
            h,
            width,
            height,
        }
    }

    /// The corner of the quadrant each point is in, relative to the center of the rectangle.
    #[inline(always)]
    fn corner(&self, simd: S, x: f32x8<S>, y: f32x8<S>) -> SimdCorner<S> {
        let Some([top_left, top_right, bottom_right, bottom_left]) = self.corners else {
            return self.corner;
        };
        let is_left = x.simd_lt(self.v0);
        let is_top = y.simd_lt(self.v0);
        let top = SimdCorner::select(simd, is_left, top_left, top_right);
        let bottom = SimdCorner::select(simd, is_left, bottom_left, bottom_right);

        SimdCorner::select(simd, is_top, top, bottom)
    }
}

#[derive(Debug, Clone, Copy)]
struct SimdCorner<S: Simd> {
    exponent: f32x8<S>,
    recip_exponent: f32x8<S>,
    r1: f32x8<S>,
}

impl<S: Simd> SimdCorner<S> {
    #[inline(always)]
    fn new(simd: S, encoded: EncodedBlurredCorner) -> Self {
        Self {
            exponent: f32x8::splat(simd, encoded.exponent),
            recip_exponent: f32x8::splat(simd, encoded.recip_exponent),
            r1: f32x8::splat(simd, encoded.r1),
        }
    }

    #[inline(always)]
    fn select(simd: S, mask: mask32x8<S>, if_true: Self, if_false: Self) -> Self {
        Self {
            exponent: simd.select_f32x8(mask, if_true.exponent, if_false.exponent),
            recip_exponent: simd.select_f32x8(
                mask,
                if_true.recip_exponent,
                if_false.recip_exponent,
            ),
            r1: simd.select_f32x8(mask, if_true.r1, if_false.r1),
        }
    }
}

#[inline(always)]
fn p_norm_distance<S: Simd>(
    simd: S,
    x: f32x8<S>,
    y: f32x8<S>,
    exponent: f32x8<S>,
    recip_exponent: f32x8<S>,
) -> f32x8<S> {
    // Note: In our case, x and y are always >= 0.

    let max_fact = x.max(y);
    let min_fact = x.min(y);

    // This is the 2D p-norm, normalized by the larger component:
    //
    //   d = (x^p + y^p)^(1/p)
    //     = (max_fact^p + min_fact^p)^(1/p)
    //     = (max_fact^p * (1 + (min_fact / max_fact)^p))^(1/p)
    //     = max_fact * (1 + t^p)^(1/p), where t = min_fact / max_fact.
    let t = simd.select_f32x8(
        max_fact.simd_eq(f32x8::splat(simd, 0.0)),
        f32x8::splat(simd, 0.0),
        min_fact / max_fact,
    );

    max_fact * (f32x8::splat(simd, 1.0) + t.powf(exponent)).powf(recip_exponent)
}

trait FloatExt<S: Simd> {
    // See https://raphlinus.github.io/audio/2018/09/05/sigmoid.html for a little
    // explanation of this approximation to the erf function.
    /// Approximate the erf function.
    fn compute_erf7(simd: S, x: Self) -> Self;
    fn powf(self, x: Self) -> Self;
}

impl<S: Simd> FloatExt<S> for f32x8<S> {
    #[inline(always)]
    fn compute_erf7(simd: S, x: Self) -> Self {
        // Clamp `x`, because for large `x` the terms here become `inf`, causing the result to be 0 or
        // `NaN`. This clamping doesn't lose any information, because `erf(±10) ≈ 1` well within `f64`
        // machine precision, let alone `f32`.
        let x = x.max(Self::splat(simd, -10.0)).min(Self::splat(simd, 10.0));
        let x = x * Self::splat(simd, core::f32::consts::FRAC_2_SQRT_PI);
        let xx = x * x;
        let p1 = Self::splat(simd, 0.0104).mul_add(xx, Self::splat(simd, 0.03395));
        let p2 = p1.mul_add(xx, Self::splat(simd, 0.24295));
        let p3 = x * xx;
        let x = p2.mul_add(p3, x);
        let denom = x.mul_add(x, Self::splat(simd, 1.0)).sqrt();
        x / denom
    }

    #[inline]
    fn powf(mut self, x: Self) -> Self {
        // TODO: SIMD
        self[0] = self[0].powf(x[0]);
        self[1] = self[1].powf(x[1]);
        self[2] = self[2].powf(x[2]);
        self[3] = self[3].powf(x[3]);
        self[4] = self[4].powf(x[4]);
        self[5] = self[5].powf(x[5]);
        self[6] = self[6].powf(x[6]);
        self[7] = self[7].powf(x[7]);

        self
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        BlurredRoundedRect, BlurredRoundedRectDraw, FillDraw, Layer, Pixmap, RenderContext,
        RenderSettings, Resources,
    };
    use alloc::vec::Vec;
    use vello_common::color::palette::css::BLACK;
    use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
    use vello_common::kurbo::{Affine, Point, Rect, RoundedRect, RoundedRectRadii, Shape};

    const SIZE: u16 = 120;
    const RECT: Rect = Rect::new(24.0, 24.0, 96.0, 96.0);
    const RADII: RoundedRectRadii = RoundedRectRadii::new(0.0, 10.0, 30.0, 20.0);

    fn alphas(draw: impl FnOnce(&mut RenderContext)) -> Vec<u8> {
        let settings = RenderSettings {
            num_threads: 0,
            ..Default::default()
        };
        let mut ctx = RenderContext::new_with(SIZE, SIZE, settings);
        draw(&mut ctx);
        ctx.flush();
        let mut pixmap = Pixmap::new(SIZE, SIZE);
        ctx.render(&mut pixmap, &mut Resources::new());
        pixmap.data().iter().map(|pixel| pixel.a).collect()
    }

    fn shape(radius: f32, std_dev: f32) -> BlurredRoundedRectDraw<'static> {
        BlurredRoundedRectDraw::new(BlurredRoundedRect {
            rect: RECT,
            radius,
            std_dev,
            color: BLACK,
        })
    }

    fn blurred(draw: BlurredRoundedRectDraw<'_>) -> Vec<u8> {
        alphas(|ctx| ctx.fill_blurred_rounded_rect(draw))
    }

    fn max_diff(a: &[u8], b: &[u8]) -> u8 {
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
    }

    #[test]
    fn equal_corner_radii_match_radius() {
        for radius in [0.0, 7.3, 200.0] {
            for std_dev in [0.0, 3.0, 20.0] {
                assert_eq!(
                    blurred(shape(1.0, std_dev).with_corner_radii(f64::from(radius))),
                    blurred(shape(radius, std_dev)),
                    "radius {radius}, std_dev {std_dev}"
                );
            }
        }
    }

    #[test]
    fn negative_corner_radii_are_zero() {
        for std_dev in [0.0, 3.0, 60.0] {
            assert_eq!(
                blurred(shape(1.0, std_dev).with_corner_radii((-3.0, 0.0, 5.0, f64::NEG_INFINITY))),
                blurred(shape(1.0, std_dev).with_corner_radii((0.0, 0.0, 5.0, 0.0))),
                "std_dev {std_dev}"
            );
        }
    }

    /// As long as the blur is small compared to the rectangle, each quadrant looks like the one of
    /// a rectangle whose corners all have that radius.
    #[test]
    fn quadrants_use_the_radius_of_their_corner() {
        let actual = blurred(shape(0.0, 4.0).with_corner_radii(RADII));
        let [top_left, top_right, bottom_right, bottom_left] =
            [0.0, 10.0, 30.0, 20.0].map(|radius| blurred(shape(radius, 4.0)));
        let size = usize::from(SIZE);

        for (idx, alpha) in actual.iter().enumerate() {
            let (x, y) = (idx % size, idx / size);
            let expected = match (x < size / 2, y < size / 2) {
                (true, true) => &top_left,
                (false, true) => &top_right,
                (false, false) => &bottom_right,
                (true, false) => &bottom_left,
            };
            assert_eq!(*alpha, expected[idx], "pixel ({x}, {y})");
        }
    }

    /// The corners stay in place when the rectangle is given with its edges swapped, and turn with
    /// the transform.
    #[test]
    fn corners_follow_rect_and_transform() {
        let expected = blurred(shape(0.0, 6.0).with_corner_radii(RADII));

        let mut swapped = shape(0.0, 6.0).with_corner_radii(RADII);
        swapped.shape.rect = Rect::new(RECT.x1, RECT.y1, RECT.x0, RECT.y0);
        assert_eq!(blurred(swapped), expected);

        let half_turn = Affine::rotate_about(core::f64::consts::PI, Point::new(60.0, 60.0));
        let mut turned = blurred(
            shape(0.0, 6.0)
                .with_corner_radii(RADII)
                .with_transform(half_turn),
        );
        turned.reverse();
        assert!(max_diff(&turned, &expected) <= 1);
    }

    #[test]
    fn inverted_corner_radii_complement_coverage() {
        let path = Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE)).to_path(0.1);
        let draw = shape(0.0, 6.0).with_corner_radii(RADII).with_path(&path);
        let sums: Vec<_> = blurred(draw)
            .into_iter()
            .zip(blurred(draw.with_inverted(true)))
            .map(|(alpha, inverted)| u16::from(alpha) + u16::from(inverted))
            .collect();

        assert!(sums.iter().all(|sum| (254..=256).contains(sum)));
    }

    /// The largest difference between `draw` and blurring a rounded rectangle with a filter.
    fn diff_to_filter(draw: BlurredRoundedRectDraw<'_>, radii: impl Into<RoundedRectRadii>) -> u8 {
        let std_dev = draw.shape.std_dev;
        let filter =
            Filter::from_primitive(FilterPrimitive::gaussian_blur(std_dev, EdgeMode::None));
        let path = RoundedRect::from_rect(RECT, radii).to_path(0.01);
        let expected = alphas(|ctx| {
            ctx.push_layer(Layer::default().with_filter(filter), Affine::IDENTITY);
            ctx.fill(FillDraw::new(&path, BLACK));
            ctx.pop_layer();
        });

        max_diff(&blurred(draw), &expected)
    }

    /// Different radii are approximated as well as a single one.
    #[test]
    fn corner_radii_match_gaussian_blur_filter() {
        for std_dev in [2.0, 4.0, 8.0, 12.0] {
            let single = [0.0, 10.0, 30.0, 20.0]
                .map(|radius| diff_to_filter(shape(radius, std_dev), f64::from(radius)))
                .into_iter()
                .max()
                .unwrap();
            let corners = diff_to_filter(shape(0.0, std_dev).with_corner_radii(RADII), RADII);

            assert!(
                corners <= single + 1,
                "std_dev {std_dev}: differs by {corners}, a single radius by {single}"
            );
        }
    }

    #[test]
    fn corner_radii_have_no_seams() {
        // Wide enough that the coverage doesn't saturate at the center of the rectangle.
        let actual = blurred(shape(0.0, 24.0).with_corner_radii((30.0, 0.0, 0.0, 0.0)));
        let size = usize::from(SIZE);
        let center = size / 2;

        for i in 0..size {
            let across_vertical = [i * size + center - 1, i * size + center];
            let across_horizontal = [(center - 1) * size + i, center * size + i];
            for [a, b] in [across_vertical, across_horizontal] {
                assert!(actual[a].abs_diff(actual[b]) <= 1, "seam at {i}");
            }
        }
    }
}
