use super::ffi::Renderer;
use super::safetensors::SafetensorsFile;
use image::codecs::jpeg::JpegEncoder;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub type Affine = [f32; 6];

#[derive(Clone)]
pub struct SourceComposition {
    pub height: usize,
    pub width: usize,
    pub crop_to_source: Affine,
    pub background: Vec<u8>, // H * W * 3 RGB24
    pub mask: Vec<f32>,      // H * W
}

pub fn resize_chw(
    image: &[f32],
    height: usize,
    width: usize,
    out_height: usize,
    out_width: usize,
    uint8_output: bool,
) -> Vec<f32> {
    let out_hw = out_height * out_width;
    let mut result = vec![0.0f32; 3 * out_hw];
    if out_height == 0 || out_width == 0 || height == 0 || width == 0 {
        return result;
    }

    let mut x0_arr = Vec::with_capacity(out_width);
    let mut x1_arr = Vec::with_capacity(out_width);
    let mut dx_arr = Vec::with_capacity(out_width);
    let w_scale = width as f32 / out_width as f32;
    for x in 0..out_width {
        let px = ((x as f32 + 0.5) * w_scale - 0.5).max(0.0);
        let x0 = (px as usize).min(width - 1);
        let x1 = (x0 + 1).min(width - 1);
        x0_arr.push(x0);
        x1_arr.push(x1);
        dx_arr.push(px - x0 as f32);
    }

    let in_hw = height * width;
    let img0 = &image[..in_hw];
    let img1 = &image[in_hw..2 * in_hw];
    let img2 = &image[2 * in_hw..3 * in_hw];
    let h_scale = height as f32 / out_height as f32;

    let process_rows = |c0: &mut [f32], c1: &mut [f32], c2: &mut [f32], y_start: usize| {
        let chunk_rows = c0.len() / out_width;
        for local_y in 0..chunk_rows {
            let y = y_start + local_y;
            let py = ((y as f32 + 0.5) * h_scale - 0.5).max(0.0);
            let y0 = (py as usize).min(height - 1);
            let y1 = (y0 + 1).min(height - 1);
            let dy = py - y0 as f32;
            let one_m_dy = 1.0 - dy;
            let y0_off = y0 * width;
            let y1_off = y1 * width;
            let r0 = &mut c0[local_y * out_width..(local_y + 1) * out_width];
            let r1 = &mut c1[local_y * out_width..(local_y + 1) * out_width];
            let r2 = &mut c2[local_y * out_width..(local_y + 1) * out_width];
            for x in 0..out_width {
                let x0 = x0_arr[x];
                let x1 = x1_arr[x];
                let dx = dx_arr[x];
                let one_m_dx = 1.0 - dx;

                let p00 = y0_off + x0;
                let p01 = y0_off + x1;
                let p10 = y1_off + x0;
                let p11 = y1_off + x1;

                let v0 = (img0[p00] * one_m_dx + img0[p01] * dx) * one_m_dy
                    + (img0[p10] * one_m_dx + img0[p11] * dx) * dy;
                let v1 = (img1[p00] * one_m_dx + img1[p01] * dx) * one_m_dy
                    + (img1[p10] * one_m_dx + img1[p11] * dx) * dy;
                let v2 = (img2[p00] * one_m_dx + img2[p01] * dx) * one_m_dy
                    + (img2[p10] * one_m_dx + img2[p11] * dx) * dy;

                if uint8_output {
                    r0[x] = (v0 + 0.5).floor();
                    r1[x] = (v1 + 0.5).floor();
                    r2[x] = (v2 + 0.5).floor();
                } else {
                    r0[x] = v0;
                    r1[x] = v1;
                    r2[x] = v2;
                }
            }
        }
    };

    let (p0, rest) = result.split_at_mut(out_hw);
    let (p1, p2) = rest.split_at_mut(out_hw);
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    if nthreads > 1 && out_hw >= 32768 {
        let rows_per_chunk = ((out_height + nthreads - 1) / nthreads).max(1);
        let chunk_elems = rows_per_chunk * out_width;
        let process_ref = &process_rows;
        std::thread::scope(|scope| {
            for (ci, ((c0, c1), c2)) in p0
                .chunks_mut(chunk_elems)
                .zip(p1.chunks_mut(chunk_elems))
                .zip(p2.chunks_mut(chunk_elems))
                .enumerate()
            {
                let y_start = ci * rows_per_chunk;
                scope.spawn(move || process_ref(c0, c1, c2, y_start));
            }
        });
    } else {
        process_rows(p0, p1, p2, 0);
    }
    result
}

pub fn inverse_affine(m: &Affine) -> Result<[f64; 6], String> {
    let det = (m[0] as f64) * (m[4] as f64) - (m[1] as f64) * (m[3] as f64);
    if !det.is_finite() || det == 0.0 {
        return Err("singular portrait transform".into());
    }
    let a = (m[4] as f64) / det;
    let b = -(m[1] as f64) / det;
    let c = -(m[3] as f64) / det;
    let d = (m[0] as f64) / det;
    Ok([
        a,
        b,
        -a * (m[2] as f64) - b * (m[5] as f64),
        c,
        d,
        -c * (m[2] as f64) - d * (m[5] as f64),
    ])
}

#[inline]
fn nearbyint_even(x: f64) -> f64 {
    x.round_ties_even()
}

pub fn crop_image_chw(
    image: &[f32],
    height: usize,
    width: usize,
    matrix: &Affine,
    out_height: usize,
    out_width: usize,
    uint8_output: bool,
) -> Result<Vec<f32>, String> {
    let m = inverse_affine(matrix)?;
    let out_hw = out_height * out_width;
    let mut output = vec![0.0f32; 3 * out_hw];
    if out_height == 0 || out_width == 0 {
        return Ok(output);
    }

    let mut dx_x = Vec::with_capacity(out_width);
    let mut dy_x = Vec::with_capacity(out_width);
    for x in 0..out_width {
        dx_x.push(nearbyint_even(m[0] * x as f64 * 1024.0));
        dy_x.push(nearbyint_even(m[3] * x as f64 * 1024.0));
    }

    let in_hw = height * width;
    let img0 = &image[..in_hw];
    let img1 = &image[in_hw..2 * in_hw];
    let img2 = &image[2 * in_hw..3 * in_hw];
    let iw = width as i32;
    let ih = height as i32;

    let process_rows = |c0: &mut [f32], c1: &mut [f32], c2: &mut [f32], y_start: usize| {
        let chunk_rows = c0.len() / out_width;
        for local_y in 0..chunk_rows {
            let y = y_start + local_y;
            let row_x = nearbyint_even((m[1] * y as f64 + m[2]) * 1024.0);
            let row_y = nearbyint_even((m[4] * y as f64 + m[5]) * 1024.0);
            let r0 = &mut c0[local_y * out_width..(local_y + 1) * out_width];
            let r1 = &mut c1[local_y * out_width..(local_y + 1) * out_width];
            let r2 = &mut c2[local_y * out_width..(local_y + 1) * out_width];
            for x in 0..out_width {
                let xx = ((row_x + dx_x[x] + 16.0) / 32.0).floor() as i64;
                let yy = ((row_y + dy_x[x] + 16.0) / 32.0).floor() as i64;
                let x0 = ((xx as f64) / 32.0).floor() as i32;
                let y0 = ((yy as f64) / 32.0).floor() as i32;
                let wx = ((xx - (x0 as i64) * 32) as f32) / 32.0;
                let wy = ((yy - (y0 as i64) * 32) as f32) / 32.0;

                let (v0, v1, v2) = if x0 >= 0 && x0 + 1 < iw && y0 >= 0 && y0 + 1 < ih {
                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;
                    let p00 = (y0 as usize) * width + (x0 as usize);
                    (
                        img0[p00] * w00
                            + img0[p00 + 1] * w10
                            + img0[p00 + width] * w01
                            + img0[p00 + width + 1] * w11,
                        img1[p00] * w00
                            + img1[p00 + 1] * w10
                            + img1[p00 + width] * w01
                            + img1[p00 + width + 1] * w11,
                        img2[p00] * w00
                            + img2[p00 + 1] * w10
                            + img2[p00 + width] * w01
                            + img2[p00 + width + 1] * w11,
                    )
                } else {
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let ix = x0 + dx;
                            let iy = y0 + dy;
                            if ix >= 0 && ix < iw && iy >= 0 && iy < ih {
                                let w = (if dx != 0 { wx } else { 1.0 - wx })
                                    * (if dy != 0 { wy } else { 1.0 - wy });
                                let p = (iy as usize) * width + (ix as usize);
                                a0 += img0[p] * w;
                                a1 += img1[p] * w;
                                a2 += img2[p] * w;
                            }
                        }
                    }
                    (a0, a1, a2)
                };

                if uint8_output {
                    r0[x] = (v0 + 0.5).floor();
                    r1[x] = (v1 + 0.5).floor();
                    r2[x] = (v2 + 0.5).floor();
                } else {
                    r0[x] = v0;
                    r1[x] = v1;
                    r2[x] = v2;
                }
            }
        }
    };

    let (p0, rest) = output.split_at_mut(out_hw);
    let (p1, p2) = rest.split_at_mut(out_hw);
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    if nthreads > 1 && out_hw >= 32768 {
        let rows_per_chunk = ((out_height + nthreads - 1) / nthreads).max(1);
        let chunk_elems = rows_per_chunk * out_width;
        let process_ref = &process_rows;
        std::thread::scope(|scope| {
            for (ci, ((c0, c1), c2)) in p0
                .chunks_mut(chunk_elems)
                .zip(p1.chunks_mut(chunk_elems))
                .zip(p2.chunks_mut(chunk_elems))
                .enumerate()
            {
                let y_start = ci * rows_per_chunk;
                scope.spawn(move || process_ref(c0, c1, c2, y_start));
            }
        });
    } else {
        process_rows(p0, p1, p2, 0);
    }
    Ok(output)
}

pub fn crop_mask_1ch(
    mask_512: &[f32],
    matrix: &Affine,
    out_height: usize,
    out_width: usize,
) -> Result<Vec<f32>, String> {
    if mask_512.len() != 512 * 512 {
        return Err("crop_mask_1ch requires 512x512 mask".into());
    }
    let m = inverse_affine(matrix)?;
    let out_hw = out_height * out_width;
    let mut output = vec![0.0f32; out_hw];
    if out_height == 0 || out_width == 0 {
        return Ok(output);
    }

    let mut dx_x = Vec::with_capacity(out_width);
    let mut dy_x = Vec::with_capacity(out_width);
    for x in 0..out_width {
        dx_x.push(nearbyint_even(m[0] * x as f64 * 1024.0));
        dy_x.push(nearbyint_even(m[3] * x as f64 * 1024.0));
    }

    let process_rows = |out_chunk: &mut [f32], y_start: usize| {
        let chunk_rows = out_chunk.len() / out_width;
        for local_y in 0..chunk_rows {
            let y = y_start + local_y;
            let row_x = nearbyint_even((m[1] * y as f64 + m[2]) * 1024.0);
            let row_y = nearbyint_even((m[4] * y as f64 + m[5]) * 1024.0);
            let out_row = &mut out_chunk[local_y * out_width..(local_y + 1) * out_width];
            for x in 0..out_width {
                let xx = ((row_x + dx_x[x] + 16.0) / 32.0).floor() as i64;
                let yy = ((row_y + dy_x[x] + 16.0) / 32.0).floor() as i64;
                let x0 = ((xx as f64) / 32.0).floor() as i32;
                let y0 = ((yy as f64) / 32.0).floor() as i32;
                let wx = ((xx - (x0 as i64) * 32) as f32) / 32.0;
                let wy = ((yy - (y0 as i64) * 32) as f32) / 32.0;
                out_row[x] = if x0 >= 0 && x0 + 1 < 512 && y0 >= 0 && y0 + 1 < 512 {
                    let p00 = (y0 as usize) * 512 + (x0 as usize);
                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;
                    mask_512[p00] * w00
                        + mask_512[p00 + 1] * w10
                        + mask_512[p00 + 512] * w01
                        + mask_512[p00 + 513] * w11
                } else {
                    let mut val = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let ix = x0 + dx;
                            let iy = y0 + dy;
                            if ix >= 0 && ix < 512 && iy >= 0 && iy < 512 {
                                let w = (if dx != 0 { wx } else { 1.0 - wx })
                                    * (if dy != 0 { wy } else { 1.0 - wy });
                                val += mask_512[(iy as usize) * 512 + (ix as usize)] * w;
                            }
                        }
                    }
                    val
                };
            }
        }
    };

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    if nthreads > 1 && out_hw >= 32768 {
        let rows_per_chunk = ((out_height + nthreads - 1) / nthreads).max(1);
        let process_ref = &process_rows;
        std::thread::scope(|scope| {
            for (ci, out_chunk) in output.chunks_mut(rows_per_chunk * out_width).enumerate() {
                let y_start = ci * rows_per_chunk;
                scope.spawn(move || process_ref(out_chunk, y_start));
            }
        });
    } else {
        process_rows(&mut output, 0);
    }
    Ok(output)
}

fn prepare_composition(
    background: &[f32],
    height: usize,
    width: usize,
    source_to_crop: &Affine,
) -> Result<SourceComposition, String> {
    let inv = inverse_affine(source_to_crop)?;
    let mut crop_to_source = [0.0f32; 6];
    for i in 0..6 {
        crop_to_source[i] = inv[i] as f32;
    }
    let hw = height * width;
    let mut bg_u8 = vec![0u8; 3 * hw];
    if hw > 0 {
        let bg0 = &background[..hw];
        let bg1 = &background[hw..2 * hw];
        let bg2 = &background[2 * hw..3 * hw];
        let nthreads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        if nthreads > 1 && hw >= 32768 {
            let px_per_chunk = ((hw + nthreads - 1) / nthreads).max(1);
            std::thread::scope(|scope| {
                for (ci, out_chunk) in bg_u8.chunks_mut(px_per_chunk * 3).enumerate() {
                    let start = ci * px_per_chunk;
                    let cnt = out_chunk.len() / 3;
                    let s0 = &bg0[start..start + cnt];
                    let s1 = &bg1[start..start + cnt];
                    let s2 = &bg2[start..start + cnt];
                    scope.spawn(move || {
                        for i in 0..cnt {
                            out_chunk[i * 3] = s0[i].clamp(0.0, 255.0) as u8;
                            out_chunk[i * 3 + 1] = s1[i].clamp(0.0, 255.0) as u8;
                            out_chunk[i * 3 + 2] = s2[i].clamp(0.0, 255.0) as u8;
                        }
                    });
                }
            });
        } else {
            for i in 0..hw {
                bg_u8[i * 3] = bg0[i].clamp(0.0, 255.0) as u8;
                bg_u8[i * 3 + 1] = bg1[i].clamp(0.0, 255.0) as u8;
                bg_u8[i * 3 + 2] = bg2[i].clamp(0.0, 255.0) as u8;
            }
        }
    }
    let mut mask = vec![0.0f32; 512 * 512];
    for y in 0..512 {
        let dy = if y < 26 {
            (25 - y) as f32 / 25.0
        } else if y >= 486 {
            (y - 486) as f32 / 25.0
        } else {
            0.0
        };
        let row = &mut mask[y * 512..(y + 1) * 512];
        for x in 0..512 {
            let dx = if x < 26 {
                (25 - x) as f32 / 25.0
            } else if x >= 486 {
                (x - 486) as f32 / 25.0
            } else {
                0.0
            };
            row[x] = 1.0 - dx.hypot(dy).min(1.0);
        }
    }
    let warped = crop_mask_1ch(&mask, &crop_to_source, height, width)?;
    Ok(SourceComposition {
        height,
        width,
        crop_to_source,
        background: bg_u8,
        mask: warped,
    })
}

fn map_points(points: &mut [f32], matrix: &Affine) -> Result<(), String> {
    let m = inverse_affine(matrix)?;
    for chunk in points.chunks_exact_mut(2) {
        let x = chunk[0] as f64;
        let y = chunk[1] as f64;
        chunk[0] = (m[0] * x + m[1] * y + m[2]) as f32;
        chunk[1] = (m[3] * x + m[4] * y + m[5]) as f32;
    }
    Ok(())
}

fn face_crop(points: &[f32], size: usize, scale: f32, vertical_offset: f32) -> Result<Affine, String> {
    let dense = points.len() == 406;
    let eye_indices: [[usize; 4]; 2] = [[33, 35, 40, 39], [87, 89, 94, 93]];
    let dense_eye_indices: [[usize; 4]; 2] = [[0, 6, 12, 18], [24, 30, 36, 42]];
    let lip_indices: [usize; 2] = if dense { [48, 66] } else { [52, 61] };

    let mut eyes = [0.0f32; 2];
    let mut lips = [0.0f32; 2];
    for axis in 0..2 {
        for eye in 0..2 {
            for i in 0..4 {
                let idx = if dense {
                    dense_eye_indices[eye][i]
                } else {
                    eye_indices[eye][i]
                };
                eyes[axis] += points[idx * 2 + axis] / 8.0;
            }
        }
        lips[axis] = (points[lip_indices[0] * 2 + axis] + points[lip_indices[1] * 2 + axis]) / 2.0;
    }

    let mut uy_x = lips[0] - eyes[0];
    let mut uy_y = lips[1] - eyes[1];
    let length = uy_x.hypot(uy_y);
    if length <= 1e-3 {
        return Err("cannot determine portrait orientation from landmarks".into());
    }
    uy_x /= length;
    uy_y /= length;
    let ux_x = uy_y;
    let ux_y = -uy_x;

    let count = (points.len() / 2) as f32;
    let mut center = [0.0f32; 2];
    for chunk in points.chunks_exact(2) {
        center[0] += chunk[0];
        center[1] += chunk[1];
    }
    center[0] /= count;
    center[1] /= count;

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for chunk in points.chunks_exact(2) {
        let x = chunk[0] - center[0];
        let y = chunk[1] - center[1];
        let px = ux_x * x + ux_y * y;
        let py = uy_x * x + uy_y * y;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }

    let extent = (max_x - min_x).max(max_y - min_y) * scale;
    if !(extent > 0.0) {
        return Err("portrait landmarks have no spatial extent".into());
    }
    let cx = (min_x + max_x) / 2.0;
    let cy = (min_y + max_y) / 2.0 + vertical_offset * extent;
    center[0] += ux_x * cx + uy_x * cy;
    center[1] += ux_y * cx + uy_y * cy;
    let s = (size as f32) / extent;
    Ok([
        s * ux_x,
        s * ux_y,
        (size as f32) / 2.0 - s * (ux_x * center[0] + ux_y * center[1]),
        -s * ux_y,
        s * ux_x,
        (size as f32) / 2.0 - s * (-ux_y * center[0] + ux_x * center[1]),
    ])
}

trait CompositeSample: Copy + Sync {
    fn to_f32(self) -> f32;
}

impl CompositeSample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

impl CompositeSample for u8 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
}

fn composite_frame_impl<T: CompositeSample>(
    rendered_ref: &[T],
    source: &SourceComposition,
) -> Result<Vec<u8>, String> {
    let plane = 512usize * 512usize;
    if rendered_ref.len() != 3 * plane {
        return Err(format!(
            "invalid rendered frame length: {} (expected {})",
            rendered_ref.len(),
            3 * plane
        ));
    }
    let w = source.width;
    let h = source.height;
    let mut result = vec![0u8; h * w * 3];
    let m = inverse_affine(&source.crop_to_source)?;
    let mut delta_x = vec![0i64; w];
    let mut delta_y = vec![0i64; w];
    for x in 0..w {
        delta_x[x] = nearbyint_even(m[0] * (x as f64) * 1024.0) as i64;
        delta_y[x] = nearbyint_even(m[3] * (x as f64) * 1024.0) as i64;
    }

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let rows_per_chunk = (h + nthreads - 1) / nthreads;
    let row_bytes = w * 3;

    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in result.chunks_mut(rows_per_chunk * row_bytes).enumerate() {
            let y_start = chunk_idx * rows_per_chunk;
            let dx_ref = &delta_x;
            let dy_ref = &delta_y;
            scope.spawn(move || {
                let chunk_rows = out_chunk.len() / row_bytes;
                for local_y in 0..chunk_rows {
                    let y = y_start + local_y;
                    let row_x = nearbyint_even((m[1] * (y as f64) + m[2]) * 1024.0) as i64 + 16;
                    let row_y = nearbyint_even((m[4] * (y as f64) + m[5]) * 1024.0) as i64 + 16;
                    let out_row = &mut out_chunk[local_y * row_bytes..(local_y + 1) * row_bytes];
                    for x in 0..w {
                        let i = y * w + x;
                        let alpha = source.mask[i];
                        if alpha == 0.0 {
                            out_row[x * 3..x * 3 + 3]
                                .copy_from_slice(&source.background[i * 3..i * 3 + 3]);
                            continue;
                        }
                        let xx = row_x + dx_ref[x];
                        let yy = row_y + dy_ref[x];
                        let x0 = if xx >= 0 { xx / 1024 } else { -((1023 - xx) / 1024) } as i32;
                        let y0 = if yy >= 0 { yy / 1024 } else { -((1023 - yy) / 1024) } as i32;
                        let wx = ((xx - (x0 as i64) * 1024) / 32) as f32 / 32.0;
                        let wy = ((yy - (y0 as i64) * 1024) / 32) as f32 / 32.0;
                        let w00 = (1.0 - wx) * (1.0 - wy);
                        let w10 = wx * (1.0 - wy);
                        let w01 = (1.0 - wx) * wy;
                        let w11 = wx * wy;
                        for c in 0..3 {
                            let mut val = 0.0f32;
                            let base = c * plane;
                            if x0 >= 0 && x0 + 1 < 512 && y0 >= 0 && y0 + 1 < 512 {
                                let p00 = base + (y0 as usize) * 512 + (x0 as usize);
                                val = rendered_ref[p00].to_f32() * w00
                                    + rendered_ref[p00 + 1].to_f32() * w10
                                    + rendered_ref[p00 + 512].to_f32() * w01
                                    + rendered_ref[p00 + 513].to_f32() * w11;
                            } else {
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        let ix = x0 + dx;
                                        let iy = y0 + dy;
                                        if (0..512).contains(&ix) && (0..512).contains(&iy) {
                                            let w_ij = (if dx != 0 { wx } else { 1.0 - wx })
                                                * (if dy != 0 { wy } else { 1.0 - wy });
                                            val += rendered_ref
                                                [base + (iy as usize) * 512 + (ix as usize)]
                                                .to_f32()
                                                * w_ij;
                                        }
                                    }
                                }
                            }
                            let blended =
                                alpha * val + (1.0 - alpha) * (source.background[i * 3 + c] as f32);
                            out_row[x * 3 + c] = blended.clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            });
        }
    });
    Ok(result)
}

pub fn inverse_affine_pub(m: &Affine) -> Result<[f64; 6], String> {
    inverse_affine(m)
}

#[allow(dead_code)]
pub fn composite_frame(mut rendered: Vec<f32>, source: &SourceComposition) -> Result<Vec<u8>, String> {
    for v in &mut rendered {
        *v = v.clamp(0.0, 1.0) * 255.0;
    }
    composite_frame_impl(&rendered, source)
}

pub fn composite_frame_u8(rendered_u8: &[u8], source: &SourceComposition) -> Result<Vec<u8>, String> {
    composite_frame_impl(rendered_u8, source)
}

pub fn encode_rgb24_jpeg(rgb: &[u8], width: usize, height: usize, quality: u8) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((width * height) / 4);
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100));
    enc.encode(rgb, width as u32, height as u32, image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("jpeg encode failed: {e}"))?;
    Ok(out)
}

// -----------------------------------------------------------------------------
// Pure-Rust CPU inference for SCRFD, Landmark106, EyeLandmark478
// -----------------------------------------------------------------------------

#[inline(always)]
fn conv_accum_plane(
    dst: &mut [f32],
    xc: &[f32],
    wc: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
) {
    for oh in 0..out_h {
        let drow = &mut dst[oh * out_w..(oh + 1) * out_w];
        for ky in 0..kh {
            let iy = (oh * sh + ky * dh) as isize - ph as isize;
            if iy < 0 || iy >= in_h as isize {
                continue;
            }
            let srow = &xc[(iy as usize) * in_w..(iy as usize + 1) * in_w];
            for kx in 0..kw {
                let wv = wc[ky * kw + kx];
                let xoff = (kx * dw) as isize - pw as isize;
                let ow_lo = if xoff < 0 {
                    (((-xoff) as usize) + sw - 1) / sw
                } else {
                    0
                }
                .min(out_w);
                let ow_hi = if (in_w as isize) <= xoff {
                    0
                } else {
                    (((in_w as isize - xoff) as usize) + sw - 1) / sw
                }
                .min(out_w);
                if ow_lo >= ow_hi {
                    continue;
                }
                let len = ow_hi - ow_lo;
                let base = (ow_lo as isize * sw as isize + xoff) as usize;
                let dr = &mut drow[ow_lo..ow_hi];
                if sw == 1 {
                    let sr = &srow[base..base + len];
                    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
                        *d += s * wv;
                    }
                } else if sw == 2 {
                    let sr = &srow[base..base + (len - 1) * 2 + 1];
                    for (i, d) in dr.iter_mut().enumerate() {
                        *d += sr[i * 2] * wv;
                    }
                } else {
                    let sr = &srow[base..base + (len - 1) * sw + 1];
                    for (i, d) in dr.iter_mut().enumerate() {
                        *d += sr[i * sw] * wv;
                    }
                }
            }
        }
    }
}

fn conv2d_nchw(
    x: &[f32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    w: &[f32],
    b: &[f32],
    out_c: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) -> (Vec<f32>, usize, usize) {
    let out_h = (in_h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    let out_w = (in_w + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
    let out_hw = out_h * out_w;
    let mut out = vec![0.0f32; out_c * out_hw];
    if out_c == 0 || out_hw == 0 {
        return (out, out_h, out_w);
    }
    let ic_per_grp = in_c / groups;
    let oc_per_grp = out_c / groups;
    let in_hw = in_h * in_w;

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let total_macs = out_c * out_hw * ic_per_grp * kh * kw;
    let use_threads = nthreads > 1 && out_c > 1 && total_macs >= 16384;
    let chunk_oc = if use_threads {
        ((out_c + nthreads - 1) / nthreads).max(1)
    } else {
        out_c
    };

    if groups == in_c && groups == out_c {
        let run_dw = |out_chunk: &mut [f32], oc_start: usize| {
            let oc_cnt = out_chunk.len() / out_hw;
            for local_c in 0..oc_cnt {
                let c = oc_start + local_c;
                let wc = &w[c * kh * kw..];
                let xc = &x[c * in_hw..];
                let dst = &mut out_chunk[local_c * out_hw..(local_c + 1) * out_hw];
                dst.fill(b[c]);
                conv_accum_plane(
                    dst, xc, wc, in_h, in_w, out_h, out_w, kh, kw, sh, sw, ph, pw, dh, dw,
                );
            }
        };
        if use_threads {
            let run_ref = &run_dw;
            std::thread::scope(|scope| {
                for (ci, out_chunk) in out.chunks_mut(chunk_oc * out_hw).enumerate() {
                    let oc_start = ci * chunk_oc;
                    scope.spawn(move || run_ref(out_chunk, oc_start));
                }
            });
        } else {
            run_dw(&mut out, 0);
        }
        return (out, out_h, out_w);
    }

    if kh == 1 && kw == 1 && ph == 0 && pw == 0 && sh == 1 && sw == 1 && groups == 1 {
        let run_1x1 = |out_chunk: &mut [f32], oc_start: usize| {
            let oc_cnt = out_chunk.len() / out_hw;
            for local_oc in 0..oc_cnt {
                let oc = oc_start + local_oc;
                let wo = &w[oc * in_c..];
                let dst = &mut out_chunk[local_oc * out_hw..(local_oc + 1) * out_hw];
                dst.fill(b[oc]);
                for ic in 0..in_c {
                    let wv = wo[ic];
                    let src = &x[ic * in_hw..(ic + 1) * in_hw];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += s * wv;
                    }
                }
            }
        };
        if use_threads {
            let run_ref = &run_1x1;
            std::thread::scope(|scope| {
                for (ci, out_chunk) in out.chunks_mut(chunk_oc * out_hw).enumerate() {
                    let oc_start = ci * chunk_oc;
                    scope.spawn(move || run_ref(out_chunk, oc_start));
                }
            });
        } else {
            run_1x1(&mut out, 0);
        }
        return (out, out_h, out_w);
    }

    let k_len = ic_per_grp * kh * kw;
    let run_gen = |out_chunk: &mut [f32], oc_start: usize| {
        let oc_cnt = out_chunk.len() / out_hw;
        for local_oc in 0..oc_cnt {
            let oc = oc_start + local_oc;
            let g = oc / oc_per_grp;
            let wo = &w[oc * k_len..];
            let dst = &mut out_chunk[local_oc * out_hw..(local_oc + 1) * out_hw];
            dst.fill(b[oc]);
            for ic_l in 0..ic_per_grp {
                let ic = g * ic_per_grp + ic_l;
                let xc = &x[ic * in_hw..];
                let wic = &wo[ic_l * kh * kw..];
                conv_accum_plane(
                    dst, xc, wic, in_h, in_w, out_h, out_w, kh, kw, sh, sw, ph, pw, dh, dw,
                );
            }
        }
    };
    if use_threads {
        let run_ref = &run_gen;
        std::thread::scope(|scope| {
            for (ci, out_chunk) in out.chunks_mut(chunk_oc * out_hw).enumerate() {
                let oc_start = ci * chunk_oc;
                scope.spawn(move || run_ref(out_chunk, oc_start));
            }
        });
    } else {
        run_gen(&mut out, 0);
    }
    (out, out_h, out_w)
}

#[derive(Deserialize)]
struct ScrfdJson {
    input: String,
    nodes: Vec<ScrfdNodeJson>,
    outputs: Vec<String>,
}

#[derive(Deserialize)]
struct ScrfdNodeJson {
    op: String,
    inputs: Vec<String>,
    output: String,
    shape: Vec<usize>,
    #[serde(default)]
    kernel: Vec<usize>,
    #[serde(default)]
    stride: Vec<usize>,
    #[serde(default)]
    padding: Vec<usize>,
    #[serde(default)]
    dilation: Vec<usize>,
    #[serde(default)]
    axes: Vec<usize>,
}

struct ScrfdNode {
    op: String,
    inputs: Vec<String>,
    output: String,
    shape: Vec<usize>,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    out_c: usize,
    in_c: usize,
    axes: Vec<usize>,
    w: Vec<f32>,
    b: Vec<f32>,
    scale: f32,
}

struct ScrfdDetector {
    input: String,
    nodes: Vec<ScrfdNode>,
    outputs: Vec<String>,
}

impl ScrfdDetector {
    fn load(cfg_path: &Path, st: &SafetensorsFile) -> Result<Self, String> {
        let text = fs::read_to_string(cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg: ScrfdJson = serde_json::from_str(&text)
            .map_err(|e| format!("bad JSON {}: {e}", cfg_path.display()))?;
        let mut nodes = Vec::with_capacity(cfg.nodes.len());
        for n in cfg.nodes {
            let prefix = format!("face/face.scrfd.{}", n.output);
            let mut node = ScrfdNode {
                op: n.op,
                inputs: n.inputs,
                output: n.output,
                shape: n.shape,
                kh: 0,
                kw: 0,
                sh: 1,
                sw: 1,
                ph: 0,
                pw: 0,
                dh: 1,
                dw: 1,
                out_c: 0,
                in_c: 0,
                axes: n.axes,
                w: Vec::new(),
                b: Vec::new(),
                scale: 1.0,
            };
            if node.op == "Conv" {
                node.out_c = n.kernel[0];
                node.in_c = n.kernel[1];
                node.kh = n.kernel[2];
                node.kw = n.kernel[3];
                node.sh = n.stride[0];
                node.sw = n.stride[1];
                node.ph = n.padding[0];
                node.pw = n.padding[1];
                node.dh = n.dilation[0];
                node.dw = n.dilation[1];
                node.w = st.tensor_f32(&format!("{prefix}.weight"))?;
                node.b = st.tensor_f32(&format!("{prefix}.bias"))?;
            } else if node.op == "Mul" {
                node.scale = st.tensor_f32(&format!("{prefix}.scale"))?[0];
            }
            nodes.push(node);
        }
        Ok(Self {
            input: cfg.input,
            nodes,
            outputs: cfg.outputs,
        })
    }

    fn run(&self, input_1x3x512x512: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        let mut vals: HashMap<&str, (Vec<f32>, Vec<usize>)> = HashMap::new();
        vals.insert(
            self.input.as_str(),
            (input_1x3x512x512.to_vec(), vec![1, 3, 512, 512]),
        );

        for n in &self.nodes {
            let (ref x, ref xshape) = vals[n.inputs[0].as_str()];
            let (out, out_shape) = match n.op.as_str() {
                "Conv" => {
                    let (y, _, _) = conv2d_nchw(
                        x, n.in_c, xshape[2], xshape[3], &n.w, &n.b, n.out_c, n.kh, n.kw, n.sh,
                        n.sw, n.ph, n.pw, n.dh, n.dw, 1,
                    );
                    (y, n.shape.clone())
                }
                "Relu" => (
                    x.iter().map(|&v| v.max(0.0)).collect(),
                    n.shape.clone(),
                ),
                "Sigmoid" => (
                    x.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                    n.shape.clone(),
                ),
                "Add" => {
                    let (ref rhs, _) = vals[n.inputs[1].as_str()];
                    (
                        x.iter().zip(rhs.iter()).map(|(&a, &b)| a + b).collect(),
                        n.shape.clone(),
                    )
                }
                "Mul" => (
                    x.iter().map(|&v| v * n.scale).collect(),
                    n.shape.clone(),
                ),
                "Resize" => {
                    let (c, ih, iw) = (xshape[1], xshape[2], xshape[3]);
                    let (oh, ow) = (n.shape[2], n.shape[3]);
                    let mut y = vec![0.0f32; c * oh * ow];
                    for ch in 0..c {
                        for oy in 0..oh {
                            let iy = oy * ih / oh;
                            for ox in 0..ow {
                                let ix = ox * iw / ow;
                                y[(ch * oh + oy) * ow + ox] = x[(ch * ih + iy) * iw + ix];
                            }
                        }
                    }
                    (y, n.shape.clone())
                }
                "MaxPool" | "AveragePool" => {
                    let (c, ih, iw) = (xshape[1], xshape[2], xshape[3]);
                    let (oh, ow) = (ih / 2, iw / 2);
                    let mut y = vec![0.0f32; c * oh * ow];
                    let is_avg = n.op == "AveragePool";
                    for ch in 0..c {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let base = (ch * ih + oy * 2) * iw + ox * 2;
                                let v00 = x[base];
                                let v01 = x[base + 1];
                                let v10 = x[base + iw];
                                let v11 = x[base + iw + 1];
                                y[(ch * oh + oy) * ow + ox] = if is_avg {
                                    0.25 * (v00 + v01 + v10 + v11)
                                } else {
                                    v00.max(v01).max(v10).max(v11)
                                };
                            }
                        }
                    }
                    (y, n.shape.clone())
                }
                "Transpose" => {
                    let rank = xshape.len();
                    let mut src_stride = vec![1usize; rank];
                    let mut dst_stride = vec![1usize; rank];
                    for i in (0..rank - 1).rev() {
                        src_stride[i] = src_stride[i + 1] * xshape[i + 1];
                        dst_stride[i] = dst_stride[i + 1] * n.shape[i + 1];
                    }
                    let mut y = vec![0.0f32; x.len()];
                    for idx in 0..x.len() {
                        let mut rem = idx;
                        let mut src_idx = 0usize;
                        for ax in 0..rank {
                            let coord = rem / dst_stride[ax];
                            rem %= dst_stride[ax];
                            src_idx += coord * src_stride[n.axes[ax]];
                        }
                        y[idx] = x[src_idx];
                    }
                    (y, n.shape.clone())
                }
                "Reshape" => (x.clone(), n.shape.clone()),
                other => return Err(format!("unsupported SCRFD op {other}")),
            };
            vals.insert(n.output.as_str(), (out, out_shape));
        }

        Ok(self
            .outputs
            .iter()
            .map(|name| vals[name.as_str()].0.clone())
            .collect())
    }
}

struct ScrfdFace {
    box_xyxy: [f32; 4],
    score: f32,
}

fn decode_scrfd_faces(heads: &[Vec<f32>], resize_scale: f32) -> Result<Vec<ScrfdFace>, String> {
    let mut candidates = Vec::new();
    for level in 0..3 {
        let stride = 8usize << level;
        let width = 512 / stride;
        let anchors = width * width * 2;
        if heads[level].len() != anchors || heads[level + 3].len() != anchors * 4 {
            return Err("SCRFD output head size mismatch".into());
        }
        for i in 0..anchors {
            let score = heads[level][i];
            if score < 0.5 {
                continue;
            }
            let x = ((i / 2) % width * stride) as f32;
            let y = ((i / 2) / width * stride) as f32;
            let bx = &heads[level + 3][i * 4..i * 4 + 4];
            candidates.push(ScrfdFace {
                box_xyxy: [
                    (x - bx[0] * stride as f32) / resize_scale,
                    (y - bx[1] * stride as f32) / resize_scale,
                    (x + bx[2] * stride as f32) / resize_scale,
                    (y + bx[3] * stride as f32) / resize_scale,
                ],
                score,
            });
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<ScrfdFace> = Vec::new();
    for cand in candidates {
        let a = cand.box_xyxy;
        let suppressed = kept.iter().any(|f| {
            let b = f.box_xyxy;
            let inter = (a[2].min(b[2]) - a[0].max(b[0]) + 1.0).max(0.0)
                * (a[3].min(b[3]) - a[1].max(b[1]) + 1.0).max(0.0);
            let aa = (a[2] - a[0] + 1.0) * (a[3] - a[1] + 1.0);
            let ab = (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
            inter / (aa + ab - inter) > 0.4
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    Ok(kept)
}

#[derive(Deserialize)]
struct Lm106Json {
    input_offset: f32,
    input_scale: f32,
    layers: Vec<Lm106LayerJson>,
}

#[derive(Deserialize)]
struct Lm106LayerJson {
    in_channels: usize,
    out_channels: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
}

struct Lm106Layer {
    cfg: Lm106LayerJson,
    w: Vec<f32>,
    b: Vec<f32>,
    slope: Vec<f32>,
    pos_scale: Vec<f32>,
}

struct FaceLandmark106 {
    input_offset: f32,
    input_scale: f32,
    layers: Vec<Lm106Layer>,
    out_w: Vec<f32>, // [212, 576]
    out_b: Vec<f32>, // [212]
}

impl FaceLandmark106 {
    fn load(cfg_path: &Path, st: &SafetensorsFile) -> Result<Self, String> {
        let text = fs::read_to_string(cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg: Lm106Json = serde_json::from_str(&text)
            .map_err(|e| format!("bad JSON {}: {e}", cfg_path.display()))?;
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, item) in cfg.layers.into_iter().enumerate() {
            let p = format!("face/face.landmarks.layers.{i}");
            layers.push(Lm106Layer {
                w: st.tensor_f32(&format!("{p}.conv.weight"))?,
                b: st.tensor_f32(&format!("{p}.conv.bias"))?,
                slope: st.tensor_f32(&format!("{p}.slope"))?,
                pos_scale: st.tensor_f32(&format!("{p}.positive_scale"))?,
                cfg: item,
            });
        }
        Ok(Self {
            input_offset: cfg.input_offset,
            input_scale: cfg.input_scale,
            layers,
            out_w: st.tensor_f32("face/face.landmarks.output.weight")?,
            out_b: st.tensor_f32("face/face.landmarks.output.bias")?,
        })
    }

    fn run(&self, input_3x192x192: &[f32]) -> Vec<f32> {
        let mut x: Vec<f32> = input_3x192x192
            .iter()
            .map(|&v| (v - self.input_offset) * self.input_scale)
            .collect();
        let (mut h, mut w) = (192usize, 192usize);
        for l in &self.layers {
            let (mut y, nh, nw) = conv2d_nchw(
                &x,
                l.cfg.in_channels,
                h,
                w,
                &l.w,
                &l.b,
                l.cfg.out_channels,
                l.cfg.kernel[0],
                l.cfg.kernel[1],
                l.cfg.stride[0],
                l.cfg.stride[1],
                l.cfg.padding[0],
                l.cfg.padding[1],
                l.cfg.dilation[0],
                l.cfg.dilation[1],
                l.cfg.groups,
            );
            let hw = nh * nw;
            for c in 0..l.cfg.out_channels {
                let sc = l.slope[c];
                let ps = l.pos_scale[c];
                let ch = &mut y[c * hw..(c + 1) * hw];
                for v in ch {
                    let val = *v;
                    *v = val * sc + val.max(0.0) * ps;
                }
            }
            x = y;
            h = nh;
            w = nw;
        }
        // Linear 576 -> 212
        let mut out = vec![0.0f32; 212];
        for o in 0..212 {
            let row = &self.out_w[o * 576..(o + 1) * 576];
            let mut acc = self.out_b[o];
            for k in 0..576 {
                acc += x[k] * row[k];
            }
            out[o] = acc;
        }
        out
    }
}

#[derive(Deserialize)]
struct EyeConfigJson {
    detector: EyeNetJson,
    mesh: EyeNetJson,
}

#[derive(Deserialize)]
struct EyeNetJson {
    input: i64,
    shape: [usize; 4],
    outputs: Vec<i64>,
    nodes: Vec<EyeNodeJson>,
}

#[derive(Deserialize)]
struct EyeNodeJson {
    op: String,
    inputs: Vec<i64>,
    output: i64,
    shape: Vec<usize>,
    #[serde(default)]
    stride: Vec<usize>,
    #[serde(default)]
    activation: i64,
    #[serde(default)]
    kernel: Vec<usize>,
    #[serde(default)]
    dilation: Vec<usize>,
    #[serde(default)]
    padding: Vec<[usize; 2]>,
    #[serde(default)]
    axis: usize,
}

struct EyeNode {
    op: String,
    inputs: Vec<i64>,
    output: i64,
    shape: Vec<usize>,
    sh: usize,
    sw: usize,
    act: i64,
    kh: usize,
    kw: usize,
    dh: usize,
    dw: usize,
    padding: Vec<[usize; 2]>,
    axis: usize,
    w: Vec<f32>,
    b: Vec<f32>,
    slope: Vec<f32>,
}

struct EyeNet {
    input: i64,
    shape: [usize; 4],
    outputs: Vec<i64>,
    nodes: Vec<EyeNode>,
}

#[inline(always)]
fn eye_conv2d_rows(
    out_chunk: &mut [f32],
    oy_start: usize,
    x: &[f32],
    n: &EyeNode,
    iw: usize,
    ic: usize,
    ow: usize,
    oc: usize,
) {
    let row_stride = ow * oc;
    let row_count = out_chunk.len() / row_stride;
    if n.kh == 1 && n.kw == 1 {
        for local_oy in 0..row_count {
            let oy = oy_start + local_oy;
            let row_base = (oy * n.sh) * iw;
            let dst_row = &mut out_chunk[local_oy * row_stride..(local_oy + 1) * row_stride];
            for ox in 0..ow {
                let ix = ox * n.sw;
                let x_pix = &x[(row_base + ix) * ic..(row_base + ix) * ic + ic];
                let dst = &mut dst_row[ox * oc..(ox + 1) * oc];
                let mut o = 0usize;
                while o + 4 <= oc {
                    let w0 = &n.w[o * ic..(o + 1) * ic];
                    let w1 = &n.w[(o + 1) * ic..(o + 2) * ic];
                    let w2 = &n.w[(o + 2) * ic..(o + 3) * ic];
                    let w3 = &n.w[(o + 3) * ic..(o + 4) * ic];
                    let mut a0 = n.b[o];
                    let mut a1 = n.b[o + 1];
                    let mut a2 = n.b[o + 2];
                    let mut a3 = n.b[o + 3];
                    for c in 0..ic {
                        let xv = x_pix[c];
                        a0 += xv * w0[c];
                        a1 += xv * w1[c];
                        a2 += xv * w2[c];
                        a3 += xv * w3[c];
                    }
                    dst[o] = a0;
                    dst[o + 1] = a1;
                    dst[o + 2] = a2;
                    dst[o + 3] = a3;
                    o += 4;
                }
                while o < oc {
                    let wo = &n.w[o * ic..(o + 1) * ic];
                    let mut acc = n.b[o];
                    for c in 0..ic {
                        acc += x_pix[c] * wo[c];
                    }
                    dst[o] = acc;
                    o += 1;
                }
            }
        }
        return;
    }

    let k_len = n.kh * n.kw * ic;
    for local_oy in 0..row_count {
        let oy = oy_start + local_oy;
        let dst_row = &mut out_chunk[local_oy * row_stride..(local_oy + 1) * row_stride];
        for ox in 0..ow {
            let dst = &mut dst_row[ox * oc..(ox + 1) * oc];
            let mut o = 0usize;
            while o + 4 <= oc {
                let wo0 = &n.w[o * k_len..(o + 1) * k_len];
                let wo1 = &n.w[(o + 1) * k_len..(o + 2) * k_len];
                let wo2 = &n.w[(o + 2) * k_len..(o + 3) * k_len];
                let wo3 = &n.w[(o + 3) * k_len..(o + 4) * k_len];
                let mut a0 = n.b[o];
                let mut a1 = n.b[o + 1];
                let mut a2 = n.b[o + 2];
                let mut a3 = n.b[o + 3];
                for ky in 0..n.kh {
                    let row_base = (oy * n.sh + ky * n.dh) * iw;
                    let ky_off = ky * n.kw * ic;
                    for kx in 0..n.kw {
                        let ix = ox * n.sw + kx * n.dw;
                        let x_pix = &x[(row_base + ix) * ic..(row_base + ix) * ic + ic];
                        let k_off = ky_off + kx * ic;
                        let w0 = &wo0[k_off..k_off + ic];
                        let w1 = &wo1[k_off..k_off + ic];
                        let w2 = &wo2[k_off..k_off + ic];
                        let w3 = &wo3[k_off..k_off + ic];
                        for c in 0..ic {
                            let xv = x_pix[c];
                            a0 += xv * w0[c];
                            a1 += xv * w1[c];
                            a2 += xv * w2[c];
                            a3 += xv * w3[c];
                        }
                    }
                }
                dst[o] = a0;
                dst[o + 1] = a1;
                dst[o + 2] = a2;
                dst[o + 3] = a3;
                o += 4;
            }
            while o < oc {
                let wo = &n.w[o * k_len..(o + 1) * k_len];
                let mut acc = n.b[o];
                for ky in 0..n.kh {
                    let row_base = (oy * n.sh + ky * n.dh) * iw;
                    let ky_off = ky * n.kw * ic;
                    for kx in 0..n.kw {
                        let ix = ox * n.sw + kx * n.dw;
                        let x_pix = &x[(row_base + ix) * ic..(row_base + ix) * ic + ic];
                        let w_pix = &wo[ky_off + kx * ic..ky_off + kx * ic + ic];
                        for c in 0..ic {
                            acc += x_pix[c] * w_pix[c];
                        }
                    }
                }
                dst[o] = acc;
                o += 1;
            }
        }
    }
}

#[inline(always)]
fn eye_depthwise_rows(
    out_chunk: &mut [f32],
    oy_start: usize,
    x: &[f32],
    n: &EyeNode,
    iw: usize,
    ow: usize,
    c: usize,
) {
    let row_stride = ow * c;
    let row_count = out_chunk.len() / row_stride;
    for local_oy in 0..row_count {
        let oy = oy_start + local_oy;
        let dst_row = &mut out_chunk[local_oy * row_stride..(local_oy + 1) * row_stride];
        for ox in 0..ow {
            let dst = &mut dst_row[ox * c..(ox + 1) * c];
            dst.copy_from_slice(&n.b[..c]);
            for ky in 0..n.kh {
                let row_base = (oy * n.sh + ky * n.dh) * iw;
                let ky_off = ky * n.kw * c;
                for kx in 0..n.kw {
                    let ix = ox * n.sw + kx * n.dw;
                    let src = &x[(row_base + ix) * c..(row_base + ix) * c + c];
                    let w_pix = &n.w[ky_off + kx * c..ky_off + kx * c + c];
                    for ch in 0..c {
                        dst[ch] += src[ch] * w_pix[ch];
                    }
                }
            }
        }
    }
}

impl EyeNet {
    fn load(name: &str, cfg: EyeNetJson, st: &SafetensorsFile) -> Result<Self, String> {
        let mut nodes = Vec::with_capacity(cfg.nodes.len());
        for n in cfg.nodes {
            let p = format!("eye/eye.{name}.{}", n.output);
            let mut node = EyeNode {
                op: n.op,
                inputs: n.inputs,
                output: n.output,
                shape: n.shape,
                sh: n.stride.get(0).copied().unwrap_or(1),
                sw: n.stride.get(1).copied().unwrap_or(1),
                act: n.activation,
                kh: n.kernel.get(0).copied().unwrap_or(1),
                kw: n.kernel.get(1).copied().unwrap_or(1),
                dh: n.dilation.get(0).copied().unwrap_or(1),
                dw: n.dilation.get(1).copied().unwrap_or(1),
                padding: n.padding,
                axis: n.axis,
                w: Vec::new(),
                b: Vec::new(),
                slope: Vec::new(),
            };
            if node.op == "CONV_2D" {
                let raw_w = st.tensor_f32(&format!("{p}.weight"))?;
                node.b = st.tensor_f32(&format!("{p}.bias"))?;
                let oc = *node.shape.get(3).ok_or_else(|| {
                    format!("EyeNet CONV_2D node {} missing output channel shape", node.output)
                })?;
                let k_area = node.kh * node.kw;
                if oc == 0 || k_area == 0 || raw_w.len() % (oc * k_area) != 0 {
                    return Err(format!(
                        "EyeNet CONV_2D node {} weight len {} incompatible with oc={}, kh={}, kw={}",
                        node.output,
                        raw_w.len(),
                        oc,
                        node.kh,
                        node.kw
                    ));
                }
                let ic = raw_w.len() / (oc * k_area);
                // Reorder from [oc, ic, kh, kw] to [oc, kh, kw, ic]
                let mut packed = vec![0.0f32; raw_w.len()];
                for o in 0..oc {
                    let src_o = o * ic * k_area;
                    let dst_o = o * k_area * ic;
                    for c in 0..ic {
                        for k in 0..k_area {
                            packed[dst_o + k * ic + c] = raw_w[src_o + c * k_area + k];
                        }
                    }
                }
                node.w = packed;
            } else if node.op == "DEPTHWISE_CONV_2D" {
                let raw_w = st.tensor_f32(&format!("{p}.weight"))?;
                node.b = st.tensor_f32(&format!("{p}.bias"))?;
                let c = *node.shape.get(3).ok_or_else(|| {
                    format!(
                        "EyeNet DEPTHWISE_CONV_2D node {} missing output channel shape",
                        node.output
                    )
                })?;
                let k_area = node.kh * node.kw;
                if c == 0 || k_area == 0 || raw_w.len() != c * k_area {
                    return Err(format!(
                        "EyeNet DEPTHWISE_CONV_2D node {} weight len {} incompatible with c={}, kh={}, kw={}",
                        node.output,
                        raw_w.len(),
                        c,
                        node.kh,
                        node.kw
                    ));
                }
                // Reorder from [c, kh, kw] to [kh, kw, c]
                let mut packed = vec![0.0f32; raw_w.len()];
                for ch in 0..c {
                    for k in 0..k_area {
                        packed[k * c + ch] = raw_w[ch * k_area + k];
                    }
                }
                node.w = packed;
            } else if node.op == "PRELU" {
                node.slope = st.tensor_f32(&format!("{p}.slope"))?;
            }
            nodes.push(node);
        }
        Ok(Self {
            input: cfg.input,
            shape: cfg.shape,
            outputs: cfg.outputs,
            nodes,
        })
    }

    fn infer(&self, input_nhwc: &[f32]) -> Result<Vec<f32>, String> {
        let mut vals: HashMap<i64, (Vec<f32>, Vec<usize>)> = HashMap::new();
        vals.insert(self.input, (input_nhwc.to_vec(), self.shape.to_vec()));
        let nthreads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);

        for n in &self.nodes {
            let (inp_x, inp_xs) = (&vals[&n.inputs[0]].0, &vals[&n.inputs[0]].1);
            if n.op == "PAD" {
                let mut ns = [0usize; 4];
                for a in 0..4 {
                    ns[a] = inp_xs[a] + n.padding[a][0] + n.padding[a][1];
                }
                let mut y = vec![0.0f32; ns[0] * ns[1] * ns[2] * ns[3]];
                let (h0, w0) = (n.padding[1][0], n.padding[2][0]);
                let c0 = n.padding[3][0];
                for h in 0..inp_xs[1] {
                    for w in 0..inp_xs[2] {
                        let dst_off = (((h + h0) * ns[2] + (w + w0)) * ns[3]) + c0;
                        let src_off = (h * inp_xs[2] + w) * inp_xs[3];
                        y[dst_off..dst_off + inp_xs[3]]
                            .copy_from_slice(&inp_x[src_off..src_off + inp_xs[3]]);
                    }
                }
                vals.insert(n.output, (y, ns.to_vec()));
                continue;
            }

            let mut padded_storage: Option<Vec<f32>> = None;
            let mut xs_arr = [
                inp_xs.first().copied().unwrap_or(1),
                inp_xs.get(1).copied().unwrap_or(1),
                inp_xs.get(2).copied().unwrap_or(1),
                inp_xs.get(3).copied().unwrap_or(1),
            ];
            if (n.op == "CONV_2D" || n.op == "DEPTHWISE_CONV_2D" || n.op == "MAX_POOL_2D")
                && n.padding.len() >= 2
                && (n.padding[0] != [0, 0] || n.padding[1] != [0, 0])
            {
                let (pt, pb) = (n.padding[0][0], n.padding[0][1]);
                let (pl, pr) = (n.padding[1][0], n.padding[1][1]);
                let (ih, iw, ic) = (xs_arr[1], xs_arr[2], xs_arr[3]);
                let (nh, nw) = (ih + pt + pb, iw + pl + pr);
                let mut padded = vec![0.0f32; nh * nw * ic];
                let row_elems = iw * ic;
                for h in 0..ih {
                    let dst = ((h + pt) * nw + pl) * ic;
                    let src = h * row_elems;
                    padded[dst..dst + row_elems].copy_from_slice(&inp_x[src..src + row_elems]);
                }
                xs_arr[1] = nh;
                xs_arr[2] = nw;
                padded_storage = Some(padded);
            }
            let x_slice: &[f32] = padded_storage.as_deref().unwrap_or(inp_x.as_slice());

            let mut out = match n.op.as_str() {
                "CONV_2D" => {
                    let (iw, ic) = (xs_arr[2], xs_arr[3]);
                    let (oh, ow, oc) = (n.shape[1], n.shape[2], n.shape[3]);
                    let mut y = vec![0.0f32; oh * ow * oc];
                    if oh > 0 && ow > 0 && oc > 0 {
                        if nthreads > 1 && oh >= 8 && oh * ow * oc >= 16384 {
                            let rows_per_chunk = ((oh + nthreads - 1) / nthreads).max(1);
                            let row_stride = ow * oc;
                            std::thread::scope(|scope| {
                                for (ci, out_chunk) in
                                    y.chunks_mut(rows_per_chunk * row_stride).enumerate()
                                {
                                    let oy_start = ci * rows_per_chunk;
                                    scope.spawn(move || {
                                        eye_conv2d_rows(
                                            out_chunk, oy_start, x_slice, n, iw, ic, ow, oc,
                                        );
                                    });
                                }
                            });
                        } else {
                            eye_conv2d_rows(&mut y, 0, x_slice, n, iw, ic, ow, oc);
                        }
                    }
                    y
                }
                "DEPTHWISE_CONV_2D" => {
                    let (iw, c) = (xs_arr[2], xs_arr[3]);
                    let (oh, ow) = (n.shape[1], n.shape[2]);
                    let mut y = vec![0.0f32; oh * ow * c];
                    if oh > 0 && ow > 0 && c > 0 {
                        if nthreads > 1 && oh >= 8 && oh * ow * c >= 16384 {
                            let rows_per_chunk = ((oh + nthreads - 1) / nthreads).max(1);
                            let row_stride = ow * c;
                            std::thread::scope(|scope| {
                                for (ci, out_chunk) in
                                    y.chunks_mut(rows_per_chunk * row_stride).enumerate()
                                {
                                    let oy_start = ci * rows_per_chunk;
                                    scope.spawn(move || {
                                        eye_depthwise_rows(
                                            out_chunk, oy_start, x_slice, n, iw, ow, c,
                                        );
                                    });
                                }
                            });
                        } else {
                            eye_depthwise_rows(&mut y, 0, x_slice, n, iw, ow, c);
                        }
                    }
                    y
                }
                "MAX_POOL_2D" => {
                    let (iw, c) = (xs_arr[2], xs_arr[3]);
                    let (oh, ow) = (n.shape[1], n.shape[2]);
                    let mut y = vec![f32::NEG_INFINITY; oh * ow * c];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let dst = &mut y[(oy * ow + ox) * c..];
                            for ky in 0..n.kh {
                                let iy = oy * n.sh + ky;
                                for kx in 0..n.kw {
                                    let ix = ox * n.sw + kx;
                                    let src = &x_slice[(iy * iw + ix) * c..];
                                    for ch in 0..c {
                                        dst[ch] = dst[ch].max(src[ch]);
                                    }
                                }
                            }
                        }
                    }
                    y
                }
                "PRELU" => {
                    let c = n.slope.len();
                    let mut y = inp_x.clone();
                    if c > 0 {
                        for px in y.chunks_mut(c) {
                            for (v, &s) in px.iter_mut().zip(n.slope.iter()) {
                                if *v < 0.0 {
                                    *v *= s;
                                }
                            }
                        }
                    }
                    y
                }
                "RELU" => inp_x.iter().map(|&v| v.max(0.0)).collect(),
                "LOGISTIC" => inp_x.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                "ADD" => {
                    let rhs = &vals[&n.inputs[1]].0;
                    inp_x.iter().zip(rhs.iter()).map(|(&a, &b)| a + b).collect()
                }
                "RESHAPE" => inp_x.clone(),
                "CONCATENATION" => {
                    if n.axis == 1 {
                        let total_len: usize = n.inputs.iter().map(|id| vals[id].0.len()).sum();
                        let mut merged = Vec::with_capacity(total_len);
                        for &inp_id in &n.inputs {
                            merged.extend_from_slice(&vals[&inp_id].0);
                        }
                        merged
                    } else {
                        let outer: usize = inp_xs[..n.axis].iter().product();
                        let inner: usize = inp_xs[n.axis + 1..].iter().product();
                        let total_ax: usize =
                            n.inputs.iter().map(|id| vals[id].1[n.axis]).sum();
                        let mut out_cat = vec![0.0f32; outer * total_ax * inner];
                        let mut ax_off = 0usize;
                        for &inp_id in &n.inputs {
                            let (ref v, ref vs) = vals[&inp_id];
                            let ax_dim = vs[n.axis];
                            for o in 0..outer {
                                let src = &v[o * ax_dim * inner..(o + 1) * ax_dim * inner];
                                let dst_off = (o * total_ax + ax_off) * inner;
                                out_cat[dst_off..dst_off + ax_dim * inner].copy_from_slice(src);
                            }
                            ax_off += ax_dim;
                        }
                        out_cat
                    }
                }
                other => return Err(format!("unsupported eye op {other}")),
            };

            if n.act == 1 {
                for v in &mut out {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
            vals.insert(n.output, (out, n.shape.clone()));
        }

        let mut res = Vec::new();
        for oid in &self.outputs {
            res.extend_from_slice(&vals[oid].0);
        }
        Ok(res)
    }
}

struct EyeLandmarkRuntime {
    detector: EyeNet,
    mesh: EyeNet,
}

impl EyeLandmarkRuntime {
    fn load(cfg_path: &Path, st: &SafetensorsFile) -> Result<Self, String> {
        let text = fs::read_to_string(cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg: EyeConfigJson = serde_json::from_str(&text)
            .map_err(|e| format!("bad JSON {}: {e}", cfg_path.display()))?;
        Ok(Self {
            detector: EyeNet::load("detector", cfg.detector, st)?,
            mesh: EyeNet::load("mesh", cfg.mesh, st)?,
        })
    }

    fn extract(&self, rgb_chw: &[f32], size: usize) -> Result<Vec<f32>, String> {
        let det_scale = 128.0f32 / (size as f32);
        let resized = crop_image_chw(
            rgb_chw,
            size,
            size,
            &[det_scale, 0.0, 0.0, 0.0, det_scale, 0.0],
            128,
            128,
            true,
        )?;
        let mut det_in = vec![0.0f32; 128 * 128 * 3];
        for i in 0..128 * 128 {
            for c in 0..3 {
                det_in[i * 3 + c] = resized[c * 128 * 128 + i] / 127.5 - 1.0;
            }
        }
        let detection = self.detector.infer(&det_in)?;

        struct FaceBox {
            coords: [f32; 16],
            score: f32,
        }
        let mut faces = Vec::new();
        for i in 0..896usize {
            let logit = detection[896 * 16 + i].clamp(-100.0, 100.0);
            let score = 1.0 / (1.0 + (-logit).exp());
            if score < 0.5 {
                continue;
            }
            let (grid, reps) = if i < 512 { (16, 2) } else { (8, 6) };
            let cell = (if i < 512 { i } else { i - 512 }) / reps;
            let anchor_x = ((cell % grid) as f32 + 0.5) / (grid as f32);
            let anchor_y = ((cell / grid) as f32 + 0.5) / (grid as f32);
            let raw = &detection[i * 16..i * 16 + 16];
            let mut coords = [0.0f32; 16];
            coords[0] = raw[0] / 128.0 + anchor_x - raw[2] / 256.0;
            coords[1] = raw[1] / 128.0 + anchor_y - raw[3] / 256.0;
            coords[2] = coords[0] + raw[2] / 128.0;
            coords[3] = coords[1] + raw[3] / 128.0;
            for pt in 0..6 {
                coords[4 + pt * 2] = raw[4 + pt * 2] / 128.0 + anchor_x;
                coords[5 + pt * 2] = raw[5 + pt * 2] / 128.0 + anchor_y;
            }
            faces.push(FaceBox { coords, score });
        }
        let best = faces
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .ok_or_else(|| "eye detector found no face".to_string())?;
        let box_c = best.coords;
        let mut averaged = [0.0f32; 16];
        let mut total = 0.0f32;
        for f in &faces {
            let cand = f.coords;
            let overlap = (box_c[2].min(cand[2]) - box_c[0].max(cand[0])).max(0.0)
                * (box_c[3].min(cand[3]) - box_c[1].max(cand[1])).max(0.0);
            let area = (box_c[2] - box_c[0]) * (box_c[3] - box_c[1])
                + (cand[2] - cand[0]) * (cand[3] - cand[1])
                - overlap;
            if overlap / area <= 0.3 {
                continue;
            }
            total += f.score;
            for j in 0..16 {
                averaged[j] += cand[j] * f.score;
            }
        }
        for v in &mut averaged {
            *v /= total;
        }
        let sz = size as f32;
        let cx = (averaged[0] + averaged[2]) * sz * 0.5;
        let cy = (averaged[1] + averaged[3]) * sz * 0.5;
        let extent = (averaged[2] - averaged[0]).max(averaged[3] - averaged[1]) * sz * 1.5;
        let angle = (averaged[7] - averaged[5]).atan2(averaged[6] - averaged[4]);
        let cosine = angle.cos();
        let sine = angle.sin();
        let scale = 256.0 / extent;
        let matrix: Affine = [
            scale * cosine,
            scale * sine,
            128.0 - scale * (cosine * cx + sine * cy),
            -scale * sine,
            scale * cosine,
            128.0 - scale * (-sine * cx + cosine * cy),
        ];
        let crop = crop_image_chw(rgb_chw, size, size, &matrix, 256, 256, true)?;
        let mut mesh_in = vec![0.0f32; 256 * 256 * 3];
        for i in 0..256 * 256 {
            for c in 0..3 {
                mesh_in[i * 3 + c] = crop[c * 256 * 256 + i] / 255.0;
            }
        }
        let pred = self.mesh.infer(&mesh_in)?;
        let mut landmarks = vec![0.0f32; 478 * 3];
        for i in 0..478 {
            let x = pred[i * 3] / 256.0 - 0.5;
            let y = pred[i * 3 + 1] / 256.0 - 0.5;
            landmarks[i * 3] = (cx + extent * (cosine * x - sine * y)) / sz;
            landmarks[i * 3 + 1] = (cy + extent * (sine * x + cosine * y)) / sz;
            landmarks[i * 3 + 2] = pred[i * 3 + 2] / 256.0 * extent / sz;
        }
        Ok(landmarks)
    }
}

fn eye_attributes(landmarks: &[f32]) -> Result<[f32; 8], String> {
    if landmarks.len() != 478 * 3 {
        return Err("eye_attributes requires 478x3 landmarks".into());
    }
    let pairs: [[usize; 8]; 2] = [
        [33, 133, 145, 159, 144, 160, 153, 158],
        [263, 362, 374, 386, 373, 387, 380, 385],
    ];
    let dist = |a: usize, b: usize| -> f32 {
        let mut s = 0.0f32;
        for ax in 0..3 {
            let d = landmarks[a * 3 + ax] - landmarks[b * 3 + ax];
            s += d * d;
        }
        s.sqrt()
    };
    let mut res = [0.0f32; 8];
    for eye in 0..2 {
        let idx = pairs[eye];
        let width = dist(idx[0], idx[1]);
        res[eye] = (dist(idx[2], idx[3]) + dist(idx[4], idx[5]) + dist(idx[6], idx[7]))
            / (width + 1e-8);
        let mut offset = [0.0f32; 3];
        let mut sq = 0.0f32;
        let center_pt = if eye != 0 { 473 } else { 468 };
        for ax in 0..3 {
            offset[ax] = landmarks[center_pt * 3 + ax]
                - (landmarks[idx[0] * 3 + ax] + landmarks[idx[1] * 3 + ax]) * 0.5;
            sq += offset[ax] * offset[ax];
        }
        let len = sq.sqrt();
        for ax in 0..3 {
            let dir = (landmarks[idx[0] * 3 + ax] - landmarks[idx[1] * 3 + ax]) / (width + 1e-8);
            res[2 + ax * 2 + eye] = (offset[ax] / (len + 1e-8) - dir) * len;
        }
    }
    Ok(res)
}

pub struct PreparedPortrait {
    pub crop_3x256x256: Vec<f32>,
    pub eyes: [f32; 8],
    pub composition: SourceComposition,
}

pub struct PortraitPrep {
    scrfd: ScrfdDetector,
    lm106: FaceLandmark106,
    eye: EyeLandmarkRuntime,
}

impl PortraitPrep {
    pub fn load(models_dir: &Path, configs_dir: &Path) -> Result<Self, String> {
        let face_st = SafetensorsFile::open(models_dir.join("ditto_face.safetensors"))?;
        let eye_st = SafetensorsFile::open(models_dir.join("ditto_eye.safetensors"))?;
        Ok(Self {
            scrfd: ScrfdDetector::load(&configs_dir.join("face-detector.json"), &face_st)?,
            lm106: FaceLandmark106::load(&configs_dir.join("face-landmark.json"), &face_st)?,
            eye: EyeLandmarkRuntime::load(&configs_dir.join("eye-config.json"), &eye_st)?,
        })
    }

    pub fn prepare_image_bytes(
        &self,
        image_bytes: &[u8],
        renderer: &mut Renderer,
        crop_scale: f32,
        crop_vy_ratio: f32,
    ) -> Result<PreparedPortrait, String> {
        let img = image::load_from_memory(image_bytes)
            .map_err(|e| format!("failed to decode portrait image: {e}"))?
            .to_rgb8();
        let mut width = img.width() as usize;
        let mut height = img.height() as usize;
        let raw = img.into_raw();
        let hw = width * height;
        let mut image = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            for c in 0..3 {
                image[c * hw + i] = raw[i * 3 + c] as f32;
            }
        }

        let factor = 1.0f64.min(1920.0 / (height.max(width) as f64));
        let mut rh = ((height as f64) * factor).round() as usize;
        let mut rw = ((width as f64) * factor).round() as usize;
        rh -= rh % 2;
        rw -= rw % 2;
        if rh == 0 || rw == 0 {
            return Err("portrait dimensions must be at least 2 pixels".into());
        }
        if rh != height || rw != width {
            image = resize_chw(&image, height, width, rh, rw, true);
            height = rh;
            width = rw;
        }

        let det_h = if height > width {
            512
        } else {
            (512.0 * (height as f32) / (width as f32)) as usize
        };
        let det_w = if width > height {
            512
        } else {
            (512.0 * (width as f32) / (height as f32)) as usize
        };
        let resized = resize_chw(&image, height, width, det_h, det_w, true);
        let mut det_in = vec![-127.5f32 / 128.0; 3 * 512 * 512];
        for c in 0..3 {
            for y in 0..det_h {
                for x in 0..det_w {
                    det_in[(c * 512 + y) * 512 + x] =
                        (resized[((2 - c) * det_h + y) * det_w + x] - 127.5) / 128.0;
                }
            }
        }
        let heads = self.scrfd.run(&det_in)?;
        let faces = decode_scrfd_faces(&heads, (det_h as f32) / (height as f32))?;
        let face = faces
            .iter()
            .max_by(|a, b| {
                let aa = (a.box_xyxy[2] - a.box_xyxy[0]) * (a.box_xyxy[3] - a.box_xyxy[1]);
                let ab = (b.box_xyxy[2] - b.box_xyxy[0]) * (b.box_xyxy[3] - b.box_xyxy[1]);
                aa.total_cmp(&ab)
            })
            .ok_or_else(|| "DITTO found no face in portrait image".to_string())?;
        let bx = face.box_xyxy;
        let l_scale = 192.0 / ((bx[2] - bx[0]).max(bx[3] - bx[1]) * 1.5);
        let lm_tf: Affine = [
            l_scale,
            0.0,
            96.0 - l_scale * (bx[2] + bx[0]) / 2.0,
            0.0,
            l_scale,
            96.0 - l_scale * (bx[3] + bx[1]) / 2.0,
        ];
        let mut lm_in = crop_image_chw(&image, height, width, &lm_tf, 192, 192, true)?;
        for i in 0..192 * 192 {
            let tmp = lm_in[i];
            lm_in[i] = lm_in[2 * 192 * 192 + i];
            lm_in[2 * 192 * 192 + i] = tmp;
        }
        let mut pts = self.lm106.run(&lm_in);
        for v in &mut pts {
            *v = (*v + 1.0) * 96.0;
        }
        map_points(&mut pts, &lm_tf)?;

        let crop_tf = face_crop(&pts, 224, 1.5, -0.1)?;
        let mut lm_crop = crop_image_chw(&image, height, width, &crop_tf, 224, 224, true)?;
        for v in &mut lm_crop {
            *v /= 255.0;
        }
        let mut pts203 = renderer.extract_landmarks203(&lm_crop)?;
        for v in &mut pts203 {
            *v *= 224.0;
        }
        map_points(&mut pts203, &crop_tf)?;

        let portrait_tf = face_crop(&pts203, 512, crop_scale, crop_vy_ratio)?;
        let aligned = crop_image_chw(&image, height, width, &portrait_tf, 512, 512, true)?;
        let composition = prepare_composition(&image, height, width, &portrait_tf)?;
        let eyes = eye_attributes(&self.eye.extract(&aligned, 512)?)?;
        let mut result = resize_chw(&aligned, 512, 512, 256, 256, true);
        for v in &mut result {
            *v /= 255.0;
        }
        Ok(PreparedPortrait {
            crop_3x256x256: result,
            eyes,
            composition,
        })
    }
}
