// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Color matrix filter implementation.

use super::FilterEffect;
use crate::filter::context::ScratchBuffer;
use vello_common::color::PremulRgba8;
use vello_common::filter::color_matrix::ColorMatrix;
#[cfg(not(feature = "std"))]
use vello_common::kurbo::common::FloatFuncs as _;
use vello_common::pixmap::Pixmap;

impl FilterEffect for ColorMatrix {
    fn execute_lowp(&self, pixmap: &mut Pixmap, _filter_scratch: &mut ScratchBuffer) {
        apply(&self.matrix, pixmap);
    }

    fn execute_highp(&self, pixmap: &mut Pixmap, _filter_scratch: &mut ScratchBuffer) {
        apply(&self.matrix, pixmap);
    }
}

fn apply(matrix: &[f32; 20], pixmap: &mut Pixmap) {
    for pixel in pixmap.data_mut() {
        *pixel = transform_pixel(matrix, *pixel);
    }
}

#[inline(always)]
fn transform_pixel(m: &[f32; 20], pixel: PremulRgba8) -> PremulRgba8 {
    // The matrix is defined on unpremultiplied colors. Transparent pixels are transparent black.
    let unpremultiply = if pixel.a == 0 {
        0.0
    } else {
        1.0 / f32::from(pixel.a)
    };
    let r = f32::from(pixel.r) * unpremultiply;
    let g = f32::from(pixel.g) * unpremultiply;
    let b = f32::from(pixel.b) * unpremultiply;
    let a = f32::from(pixel.a) / 255.0;

    let channel = |m: &[f32]| (m[0] * r + m[1] * g + m[2] * b + m[3] * a + m[4]).clamp(0.0, 1.0);
    let alpha = channel(&m[15..20]);

    PremulRgba8 {
        r: (channel(&m[0..5]) * alpha * 255.0).round() as u8,
        g: (channel(&m[5..10]) * alpha * 255.0).round() as u8,
        b: (channel(&m[10..15]) * alpha * 255.0).round() as u8,
        a: (alpha * 255.0).round() as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FillDraw, Layer, RenderContext, RenderSettings, Resources};
    use alloc::sync::Arc;
    use vello_common::filter_effects::{
        Filter, FilterFunction, FilterGraph, FilterPrimitive, matrices,
    };
    use vello_common::kurbo::{Affine, Rect};
    use vello_common::peniko::Color;

    fn premul(r: u8, g: u8, b: u8, a: u8) -> PremulRgba8 {
        PremulRgba8 { r, g, b, a }
    }

    /// Apply `matrix` to a single pixel, checking that both pipelines agree.
    fn filter_pixel(matrix: [f32; 20], pixel: PremulRgba8) -> PremulRgba8 {
        let filter = ColorMatrix::new(matrix);
        let mut scratch = ScratchBuffer::new();
        let [lowp, highp] =
            [ColorMatrix::execute_lowp, ColorMatrix::execute_highp].map(|execute| {
                let mut pixmap = Pixmap::new(1, 1);
                pixmap.set_pixel(0, 0, pixel);
                execute(&filter, &mut pixmap, &mut scratch);
                pixmap.sample(0, 0)
            });
        assert_eq!(lowp, highp, "the pipelines should agree");
        lowp
    }

    /// Draw a rectangle in `color` into a layer with `filter`, and return a pixel inside of it.
    fn draw_filtered(filter: Filter, color: Color) -> PremulRgba8 {
        let settings = RenderSettings {
            num_threads: 0,
            ..Default::default()
        };
        let mut ctx = RenderContext::new_with(24, 24, settings);
        ctx.push_layer(Layer::default().with_filter(filter), Affine::IDENTITY);
        ctx.fill(FillDraw::new(Rect::new(6.0, 6.0, 18.0, 18.0), color));
        ctx.pop_layer();
        ctx.flush();

        let mut pixmap = Pixmap::new(24, 24);
        ctx.render(&mut pixmap, &mut Resources::new());
        assert_eq!(
            pixmap.sample(2, 2),
            premul(0, 0, 0, 0),
            "pixels outside of the content should stay transparent"
        );
        pixmap.sample(12, 12)
    }

    #[test]
    fn identity_preserves_translucent_colors() {
        for alpha in [1, 77, 128, 255] {
            for value in 0..=alpha {
                let pixel = premul(value, alpha - value, value / 2, alpha);
                assert_eq!(filter_pixel(matrices::IDENTITY, pixel), pixel);
            }
        }
    }

    /// The matrix applies to unpremultiplied colors: half-transparent white inverts to
    /// half-transparent black, not to half-transparent gray.
    #[test]
    fn matrix_applies_to_unpremultiplied_colors() {
        assert_eq!(
            filter_pixel(matrices::invert(1.0), premul(128, 128, 128, 128)),
            premul(0, 0, 0, 128)
        );
        assert_eq!(
            filter_pixel(matrices::contrast(2.0), premul(100, 50, 25, 128)),
            premul(128, 36, 0, 128)
        );
    }

    #[test]
    fn constant_offset_keeps_transparent_pixels_transparent() {
        assert_eq!(
            filter_pixel(matrices::invert(1.0), premul(0, 0, 0, 0)),
            premul(0, 0, 0, 0)
        );
    }

    #[test]
    fn alpha_row_is_applied() {
        let mut luminance_to_alpha = [0.0; 20];
        luminance_to_alpha[15..18].copy_from_slice(&[0.2126, 0.7152, 0.0722]);
        assert_eq!(
            filter_pixel(luminance_to_alpha, premul(255, 0, 0, 255)),
            premul(0, 0, 0, 54)
        );
    }

    #[test]
    fn filter_functions() {
        let red = Color::from_rgb8(255, 0, 0);
        let brown = Color::from_rgb8(150, 100, 50);

        for (function, color, expected) in [
            (
                FilterFunction::Brightness { amount: 1.2 },
                Color::from_rgb8(100, 50, 250),
                premul(120, 60, 255, 255),
            ),
            (
                FilterFunction::Contrast { amount: 3.0 },
                Color::from_rgb8(200, 100, 50),
                premul(255, 45, 0, 255),
            ),
            (
                FilterFunction::Grayscale { amount: 1.0 },
                red,
                premul(54, 54, 54, 255),
            ),
            (
                FilterFunction::Grayscale { amount: 2.0 },
                red,
                premul(54, 54, 54, 255),
            ),
            (
                FilterFunction::Grayscale { amount: 0.0 },
                brown,
                premul(150, 100, 50, 255),
            ),
            (
                FilterFunction::HueRotate { angle: 120.0 },
                red,
                premul(0, 113, 0, 255),
            ),
            (
                FilterFunction::HueRotate { angle: 0.0 },
                brown,
                premul(150, 100, 50, 255),
            ),
            (
                FilterFunction::Invert { amount: 1.0 },
                Color::from_rgb8(30, 60, 90),
                premul(225, 195, 165, 255),
            ),
            (
                FilterFunction::Opacity { amount: 0.4 },
                Color::WHITE,
                premul(102, 102, 102, 102),
            ),
            (
                FilterFunction::Saturate { amount: 2.0 },
                brown,
                premul(193, 93, 0, 255),
            ),
            (
                FilterFunction::Sepia { amount: 1.0 },
                red,
                premul(100, 89, 69, 255),
            ),
        ] {
            assert_eq!(
                draw_filtered(Filter::from_function(function.clone()), color),
                expected,
                "{function:?}"
            );
        }
    }

    #[test]
    fn chained_matrices_apply_in_order() {
        let chain = |matrices: [[f32; 20]; 2]| {
            let mut graph = FilterGraph::new();
            for matrix in matrices {
                graph.add(FilterPrimitive::ColorMatrix { matrix }, None);
            }
            Filter {
                graph: Arc::new(graph),
            }
        };
        let darken = matrices::brightness(0.4);
        let invert = matrices::invert(1.0);

        assert_eq!(
            draw_filtered(chain([darken, invert]), Color::WHITE),
            premul(153, 153, 153, 255)
        );
        assert_eq!(
            draw_filtered(chain([invert, darken]), Color::WHITE),
            premul(0, 0, 0, 255)
        );
    }
}
