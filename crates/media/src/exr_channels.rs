//! The picture of a multi-layer OpenEXR file that the `image` crate's decoder refuses (no
//! unnamed RGB layer: Blender's `ViewLayer.Combined.R`, Nuke's `beauty.R`, …), read with the
//! pure-Rust `exr` crate, and the check for compressions this build can't decompress.
//!
//! Every channel of a layer is read into a plane named `layer.channel` (or just `channel` for the
//! unnamed layer), placed in the display window (pixels outside a layer's data window are 0, or
//! the background depth for depth channels); only the planes the picture is made of are decoded.

use effectcraft_raster::Image;
use exr::block::UncompressedBlock;
use exr::block::chunk::TileCoordinates;
use exr::image::read::image::ReadImage;
use exr::image::read::layers::{ChannelsReader, ReadAllLayers, ReadChannels};
use exr::meta::attribute::SampleType;
use exr::meta::header::Header;

use crate::convert::{AlphaOp, float_to_image};

/// The largest display window decoded (16384²; vector footage and Continuously Rasterize
/// stop at the same size).
const MAX_DISPLAY_PIXELS: usize = 1 << 28;

/// Depth written where a depth channel has no data (outside its data window).
const BACKGROUND_DEPTH: f32 = 1.0e10;

/// A file's decoded channels: named planes of `width × height` `f32`s, row-major.
#[derive(Clone, Debug, Default, PartialEq)]
struct Channels {
    width: u32,
    height: u32,
    /// Named planes (`R`, `diffuse.R`, `depth.Z`, …).
    planes: Vec<(String, Vec<f32>)>,
}

impl Channels {
    /// A plane by exact name (case-insensitive).
    fn get(&self, name: &str) -> Option<&[f32]> {
        self.planes.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_slice())
    }

    fn names(&self) -> Vec<&str> {
        self.planes.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// The layers of the planes (OpenEXR layers: the name before the last `.`; `""` for the
    /// unnamed layer), in plane order.
    fn layers(&self) -> Vec<&str> {
        let mut out: Vec<&str> = vec![];
        for (n, _) in &self.planes {
            let (layer, _) = split_channel(n);
            if !out.contains(&layer) {
                out.push(layer);
            }
        }
        out
    }

    /// A layer's planes as the names to show in red, green, blue and alpha (`""` = none): its
    /// R, G, B, A channels (or red / green / blue / alpha, X / Y / Z, U / V); a layer of one
    /// channel (depth, an ID) shows it in all three colours.
    fn layer_rgba(&self, layer: &str) -> [String; 4] {
        let chans: Vec<&str> = self.planes.iter().map(|(n, _)| n.as_str()).filter(|n| split_channel(n).0 == layer).collect();
        let pick = |names: &[&str]| -> String {
            chans.iter().find(|c| names.iter().any(|n| split_channel(c).1.eq_ignore_ascii_case(n))).map_or(String::new(), |c| c.to_string())
        };
        if let [one] = chans.as_slice() {
            return [one.to_string(), one.to_string(), one.to_string(), String::new()];
        }
        [pick(&["R", "red", "X", "U"]), pick(&["G", "green", "Y", "V"]), pick(&["B", "blue", "Z"]), pick(&["A", "alpha"])]
    }
}

/// A channel name's layer and channel: `diffuse.R` → (`diffuse`, `R`), `ViewLayer.Combined.R`
/// → (`ViewLayer.Combined`, `R`), `Z` → (`""`, `Z`).
fn split_channel(name: &str) -> (&str, &str) {
    name.rsplit_once('.').unwrap_or(("", name))
}

fn is_depth(name: &str) -> bool {
    let last = name.rsplit('.').next().unwrap_or(name);
    last.eq_ignore_ascii_case("z") || name.to_ascii_lowercase().contains("depth")
}

/// Full plane name of a channel in a part: `part.channel`, except that Blender 5 writes one part
/// per pass whose channels already carry the full name (part `ViewLayer.Depth` holds
/// `ViewLayer.Depth.Z`), which is kept as is instead of doubling the prefix.
fn channel_name(part: Option<&str>, channel: &str) -> String {
    match part {
        Some(p) if channel.strip_prefix(p).is_some_and(|rest| rest.starts_with('.')) => channel.to_string(),
        Some(p) => format!("{p}.{channel}"),
        None => channel.to_string(),
    }
}

/// The part name channels are prefixed with (`None`: unnamed).
fn part_name(header: &Header) -> Option<String> {
    header.own_attributes.layer_name.as_ref().map(|t| t.to_string()).filter(|s| !s.is_empty())
}

/// Why an OpenEXR file's pixels can't be decoded when its headers name a compression this build
/// can't decompress (HTJ2K, OpenEXR 3.4's High-Throughput JPEG 2000): the decoders only said
/// "no non-deep rgb channels" or showed a transparent frame. `None` for other files.
pub fn unsupported_compression(bytes: &[u8]) -> Option<&'static str> {
    use exr::compression::Compression;
    let meta = exr::meta::MetaData::read_from_buffered(std::io::Cursor::new(bytes), false).ok()?;
    meta.headers
        .iter()
        .any(|h| matches!(h.compression, Compression::HTJ2K32 | Compression::HTJ2K256))
        .then_some("OpenEXR HTJ2K compression isn't supported yet: re-save the file with ZIP, PIZ or DWAA compression")
}

/// Which channels a decode keeps, by plane name, and the display window they are placed in
/// (the first part's, as the `exr` crate reports the image's).
struct Planes<'k> {
    keep: &'k dyn Fn(&str) -> bool,
    display: exr::meta::attribute::IntegerBounds,
    /// Set when a plane's memory couldn't be had.
    short: &'k std::cell::Cell<bool>,
}

/// One part's kept channels while it is decoded: each line of samples goes straight into its
/// channel's display-window plane (no copy of the part's samples in their own type first).
struct PlanesReader {
    /// Per channel of the part: its plane name, sample type and plane (`None`: not kept).
    planes: Vec<Option<(String, SampleType, Vec<f32>)>>,
    /// The data window's position in the display window, and the data window's and display
    /// window's sizes.
    offset: (i64, i64),
    layer: (usize, usize),
    display: (usize, usize),
    f16s: Vec<exr::prelude::f16>,
    u32s: Vec<u32>,
    f32s: Vec<f32>,
}

impl<'s> ReadChannels<'s> for Planes<'_> {
    type Reader = PlanesReader;

    fn create_channels_reader(&'s self, header: &Header) -> exr::error::Result<PlanesReader> {
        if header.deep {
            return Err(exr::error::Error::NotSupported("deep data".into()));
        }
        let dw = self.display;
        let display = (dw.size.0, dw.size.1);
        // Each channel is a display-window plane: a 60000² window over a 1×1 data window was a
        // multi-gigabyte allocation per channel.
        let n = display.0.checked_mul(display.1).filter(|n| *n > 0 && *n <= MAX_DISPLAY_PIXELS).ok_or(exr::error::Error::Invalid("display window".into()))?;
        let prefix = part_name(header);
        let pos = header.own_attributes.layer_position;
        let offset = (i64::from(pos.0) - i64::from(dw.position.0), i64::from(pos.1) - i64::from(dw.position.1));
        let mut planes = Vec::with_capacity(header.channels.list.len());
        for ch in header.channels.list.iter() {
            let name = channel_name(prefix.as_deref(), &ch.name.to_string());
            if !(self.keep)(&name) {
                planes.push(None);
                continue;
            }
            let fill = if is_depth(&name) { BACKGROUND_DEPTH } else { 0.0 };
            // Within the limit, the memory may still not be there: a refusal, not an abort.
            let Some(plane) = effectcraft_raster::try_filled(n, fill) else {
                self.short.set(true);
                return Err(exr::error::Error::NotSupported("memory for the channels".into()));
            };
            planes.push(Some((name, ch.sample_type, plane)));
        }
        Ok(PlanesReader { planes, offset, layer: (header.layer_size.0, header.layer_size.1), display, f16s: vec![], u32s: vec![], f32s: vec![] })
    }
}

impl ChannelsReader for PlanesReader {
    type Channels = Vec<(String, Vec<f32>)>;

    fn filter_block(&self, tile: TileCoordinates) -> bool {
        tile.is_largest_resolution_level() && self.planes.iter().any(Option::is_some)
    }

    fn read_block(&mut self, header: &Header, block: UncompressedBlock) -> exr::error::UnitResult {
        let ((lw, lh), (w, h)) = (self.layer, self.display);
        for line in block.lines(&header.channels) {
            let Some(Some((_, kind, plane))) = self.planes.get_mut(line.location.channel) else { continue };
            let (x0, y, count) = (line.location.position.0, line.location.position.1, line.location.sample_count);
            // The samples of data-window row `y`, columns `x0..x0 + count`, at display row `ty`
            // from display column `tx0`; clipped to the display window.
            if y >= lh || x0.checked_add(count).is_none_or(|end| end > lw) {
                continue;
            }
            let Some(ty) = usize::try_from(y as i64 + self.offset.1).ok().filter(|ty| *ty < h) else { continue };
            let tx0 = x0 as i64 + self.offset.0;
            let skip = usize::try_from(-tx0).unwrap_or(0).min(count);
            let tx = usize::try_from(tx0.max(0)).unwrap_or(usize::MAX);
            let take = (count - skip).min(w.saturating_sub(tx));
            let start = ty.checked_mul(w).and_then(|row| row.checked_add(tx));
            let Some(dst) = start.filter(|_| take > 0).and_then(|s| plane.get_mut(s..s.checked_add(take)?)) else { continue };
            match kind {
                SampleType::F16 => {
                    self.f16s.resize(count, exr::prelude::f16::ZERO);
                    line.read_samples_into_slice(&mut self.f16s)?;
                    for (d, s) in dst.iter_mut().zip(self.f16s.iter().skip(skip)) {
                        *d = s.to_f32();
                    }
                }
                SampleType::F32 => {
                    self.f32s.resize(count, 0.0);
                    line.read_samples_into_slice(&mut self.f32s)?;
                    for (d, s) in dst.iter_mut().zip(self.f32s.iter().skip(skip)) {
                        *d = *s;
                    }
                }
                SampleType::U32 => {
                    self.u32s.resize(count, 0);
                    line.read_samples_into_slice(&mut self.u32s)?;
                    for (d, s) in dst.iter_mut().zip(self.u32s.iter().skip(skip)) {
                        *d = *s as f32;
                    }
                }
            }
        }
        Ok(())
    }

    fn into_channels(self) -> Vec<(String, Vec<f32>)> {
        self.planes.into_iter().flatten().map(|(name, _, data)| (name, data)).collect()
    }
}

/// The most bytes of planes one decode allocates (every kept channel is a display-window plane
/// of f32, allocated before any pixels are read): a header can ask for far more than the file
/// holds.
#[cfg(target_pointer_width = "64")]
const MAX_DECODE_BYTES: usize = 8 << 30;
#[cfg(not(target_pointer_width = "64"))]
const MAX_DECODE_BYTES: usize = 512 << 20;

/// Why a file's channels weren't decoded.
#[derive(Debug, PartialEq)]
enum Refused {
    /// Not a readable OpenEXR file.
    Unreadable,
    /// Its kept channels need more memory than [`MAX_DECODE_BYTES`] (the reason, to show).
    TooLarge(String),
}

/// Bytes the planes of the channels `keep` names would take (`None`: not a readable header).
fn planes_bytes(meta: &exr::meta::MetaData, keep: &dyn Fn(&str) -> bool) -> Option<usize> {
    let dw = meta.headers.first()?.shared_attributes.display_window;
    let n = dw.size.0.checked_mul(dw.size.1)?;
    let mut kept = 0usize;
    for header in meta.headers.iter() {
        let prefix = part_name(header);
        kept = kept.saturating_add(header.channels.list.iter().filter(|ch| keep(&channel_name(prefix.as_deref(), &ch.name.to_string()))).count());
    }
    Some(n.saturating_mul(kept).saturating_mul(std::mem::size_of::<f32>()))
}

/// Decode the channels of an EXR file's bytes that `keep` names (by plane name).
fn decode(bytes: &[u8], keep: &dyn Fn(&str) -> bool) -> Result<Channels, Refused> {
    let meta = exr::meta::MetaData::read_from_buffered(std::io::Cursor::new(bytes), false).map_err(|_| Refused::Unreadable)?;
    let display = meta.headers.first().ok_or(Refused::Unreadable)?.shared_attributes.display_window;
    let need = planes_bytes(&meta, keep).ok_or(Refused::Unreadable)?;
    let gb = |b: usize| b as f64 / f64::from(1u32 << 30);
    let needs = format!("its {}×{} OpenEXR channels need {:.1} GB of memory", display.size.0, display.size.1, gb(need));
    if need > MAX_DECODE_BYTES {
        return Err(Refused::TooLarge(format!("{needs}, more than the {:.1} GB one file may use", gb(MAX_DECODE_BYTES))));
    }
    let short = std::cell::Cell::new(false);
    let read = ReadImage::new(ReadAllLayers { read_channels: Planes { keep, display, short: &short } }, |_| {});
    let img = read.from_buffered(std::io::Cursor::new(bytes)).map_err(|_| {
        if short.get() { Refused::TooLarge(format!("{needs}, more than is free now: close other programs or use fewer channels")) } else { Refused::Unreadable }
    })?;
    let dw = img.attributes.display_window;
    let planes = img.layer_data.into_iter().flat_map(|layer| layer.channel_data).collect();
    Ok(Channels { width: dw.size.0 as u32, height: dw.size.1 as u32, planes })
}

/// Names of the beauty pass, most preferred first, matched against the last part of a layer's
/// name (Blender's `ViewLayer.Combined` is `Combined`): Blender's Combined pass and its
/// compositor's File Output default `Image`, the beauty / rgba / rgb / color of Nuke, Arnold and
/// V-Ray.
const BEAUTY: [&str; 7] = ["combined", "beauty", "image", "rgba", "rgb", "color", "colour"];

/// A data pass, never the picture: Cryptomatte (`CryptoMaterial00`), depth, mist, normals,
/// motion vectors, positions, UVs and object / material indices.
fn is_data_layer(layer: &str) -> bool {
    let last = layer.rsplit('.').next().unwrap_or(layer).to_ascii_lowercase();
    last.starts_with("crypto")
        || ["z", "uv", "id", "mist", "indexob", "indexma"].contains(&last.as_str())
        || ["depth", "normal", "vector", "position", "velocity", "motion", "objectid", "materialid"].iter().any(|k| last.contains(k))
}

/// The layer whose colour a multi-layer file shows (see [`layered_image`]).
fn picture_layer<'a>(aux: &Channels, layers: &[&'a str]) -> Option<&'a str> {
    // Colour layers: three different channels (not one channel, such as depth, shown in all).
    let rgb: Vec<&str> = layers
        .iter()
        .copied()
        .filter(|l| {
            let [r, g, b, _] = aux.layer_rgba(l);
            !r.is_empty() && !g.is_empty() && !b.is_empty() && r != g
        })
        .collect();
    let last = |l: &str| l.rsplit('.').next().unwrap_or(l).to_ascii_lowercase();
    let pictures = || rgb.iter().filter(|l| !is_data_layer(l));
    // The unnamed layer (plain R, G, B), then the beauty pass by name.
    rgb.iter()
        .find(|l| l.is_empty())
        .or_else(|| BEAUTY.iter().find_map(|k| rgb.iter().find(|l| last(l) == *k)))
        .or_else(|| pictures().find(|l| ["combined", "beauty"].iter().any(|k| last(l).contains(k))))
        .or_else(|| pictures().next())
        .or_else(|| layers.iter().find(|l| !is_data_layer(l)))
        .or_else(|| rgb.first())
        .or_else(|| layers.first())
        .copied()
}

/// The planes a multi-layer file's picture is made of (see [`layered_image`]): red, green, blue
/// (one channel thrice for grey) and alpha, by name. Only the names of `aux` are read.
fn picture_names(aux: &Channels) -> Option<([String; 3], Option<String>)> {
    let layers = aux.layers();
    let colour = picture_layer(aux, &layers)?;
    let names = aux.layer_rgba(colour);
    // A layer without R, G and B channels shows its first channel as grey.
    let first = aux.names().into_iter().find(|n| split_channel(n).0 == colour).unwrap_or_default();
    let pick = |k: usize| names.get(k).map(String::as_str).filter(|n| !n.is_empty()).unwrap_or(first).to_string();
    let a = names.get(3).filter(|n| !n.is_empty() && aux.get(n).is_some()).cloned();
    Some(([pick(0), pick(1), pick(2)], a))
}

/// The channels of the picture of a multi-layer file and nothing else (names first from the
/// headers, then only those channels decoded; in a multi-part file the other parts' pixels are
/// not even decompressed), with the names of its planes.
fn picture_only(bytes: &[u8]) -> Result<(Channels, [String; 3], Option<String>), Refused> {
    let meta = exr::meta::MetaData::read_from_buffered(std::io::Cursor::new(bytes), false).map_err(|_| Refused::Unreadable)?;
    let mut names = Channels::default();
    for header in meta.headers.iter() {
        let prefix = part_name(header);
        names.planes.extend(header.channels.list.iter().map(|ch| (channel_name(prefix.as_deref(), &ch.name.to_string()), vec![])));
    }
    let (rgb, a) = picture_names(&names).ok_or(Refused::Unreadable)?;
    // Planes are looked up by name ignoring case, so every channel that could answer is kept.
    let keep = |n: &str| rgb.iter().chain(&a).any(|k| k.eq_ignore_ascii_case(n));
    let decoded = decode(bytes, &keep)?;
    Ok((decoded, rgb, a))
}

/// The picture of a multi-layer OpenEXR file without an unnamed RGB layer (Blender's
/// `ViewLayer.Combined.R`, the compositor's `Image.R`, Nuke's `beauty.R`, …), which the image
/// decoder rejects: the beauty pass by name (`BEAUTY`), else the first colour layer that is not a
/// data pass (never Cryptomatte, depth or normals), else the first channel as grey. Linear,
/// straight RGBA as the file stores it. `None` when it is not a readable EXR.
pub fn layered_image(bytes: &[u8]) -> Option<image::DynamicImage> {
    let (aux, rgb, a) = picture_only(bytes).ok()?;
    let [r, g, b] = [aux.get(&rgb[0])?, aux.get(&rgb[1])?, aux.get(&rgb[2])?];
    let a = match &a {
        Some(n) => Some(aux.get(n)?),
        None => None,
    };
    let n = (aux.width as usize).checked_mul(aux.height as usize)?;
    let mut data = Vec::with_capacity(n.checked_mul(4)?);
    for i in 0..n {
        data.extend([r.get(i)?, g.get(i)?, b.get(i)?].map(|v| *v));
        if let Some(a) = a {
            data.push(*a.get(i)?);
        }
    }
    match a {
        Some(_) => image::Rgba32FImage::from_raw(aux.width, aux.height, data).map(image::DynamicImage::ImageRgba32F),
        None => image::Rgb32FImage::from_raw(aux.width, aux.height, data).map(image::DynamicImage::ImageRgb32F),
    }
}

/// The picture made of planes `rgb` and `a` (opaque without one) of `aux`, as
/// [`crate::convert::dynamic_to_image`] makes it of the same values. `None` when a plane is
/// missing or short.
fn planes_picture(aux: &Channels, rgb: [&[f32]; 3], a: Option<&[f32]>, op: AlphaOp) -> Option<Image> {
    let n = (aux.width as usize).checked_mul(aux.height as usize)?;
    if rgb.iter().chain(&a).any(|p| p.len() < n) {
        return None;
    }
    let [r, g, b] = rgb;
    let at = |p: &[f32], i: usize| p.get(i).copied().unwrap_or(0.0);
    Some(float_to_image(aux.width, aux.height, op, |i| [at(r, i), at(g, i), at(b, i), a.map_or(1.0, |a| at(a, i))]))
}

/// The picture of a multi-layer EXR's bytes ([`layered_image`]'s rule) as an [`Image`], decoded
/// of the picture's channels alone. `Err(Some(why))` when the file is too large to decode,
/// `Err(None)` when it isn't a readable multi-layer EXR.
pub(crate) fn layered_picture(bytes: &[u8], op: AlphaOp) -> Result<Image, Option<String>> {
    let (aux, rgb, a) = picture_only(bytes).map_err(|r| match r {
        Refused::TooLarge(why) => Some(why),
        Refused::Unreadable => None,
    })?;
    let plane = |n: &str| aux.get(n).ok_or(None);
    let a = match &a {
        Some(n) => Some(plane(n)?),
        None => None,
    };
    planes_picture(&aux, [plane(&rgb[0])?, plane(&rgb[1])?, plane(&rgb[2])?], a, op).ok_or(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An EXR file of `layers` (with their display window `display`).
    fn file(layers: Vec<exr::prelude::Layer<exr::prelude::AnyChannels<exr::prelude::FlatSamples>>>, display: exr::prelude::IntegerBounds) -> Vec<u8> {
        use exr::prelude::*;
        let image = Image::from_layers(ImageAttributes::new(display), layers);
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        bytes.into_inner()
    }

    /// Every channel of an EXR file's bytes. `None` when it is not a readable EXR.
    fn read_all(bytes: &[u8]) -> Option<Channels> {
        decode(bytes, &|_| true).ok()
    }

    /// Each line of samples goes straight into its display-window plane: a data window
    /// inside the display window is placed with the fill around it (the background depth for
    /// depth), one partly outside is clipped, never out of bounds; half and uint samples are
    /// converted as the file stores them.
    #[test]
    fn channels_are_placed_in_the_display_window() {
        use exr::prelude::*;
        let half = |x: f32| f16::from_f32(x);
        let part = |pos: (i32, i32), size: (usize, usize), list: Vec<AnyChannel<FlatSamples>>| {
            let attrs = LayerAttributes { layer_position: Vec2(pos.0, pos.1), ..Default::default() };
            Layer::new(size, attrs, Encoding::FAST_LOSSLESS, AnyChannels::sort(list.into()))
        };
        let display = IntegerBounds::from_dimensions((3, 2));
        // A 2×1 data window at (1, 1).
        let inside = file(
            vec![part(
                (1, 1),
                (2, 1),
                vec![AnyChannel::new("G", FlatSamples::F16(vec![half(1.0), half(2.0)])), AnyChannel::new("Z", FlatSamples::U32(vec![7, 8]))],
            )],
            display,
        );
        let aux = read_all(&inside).unwrap();
        assert_eq!(aux.get("G").unwrap(), [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
        let bg = BACKGROUND_DEPTH;
        assert_eq!(aux.get("Z").unwrap(), [bg, bg, bg, bg, 7.0, 8.0]);
        // A 2×2 data window at (2, -1): only its bottom-left sample lands at (2, 0).
        let off = file(vec![part((2, -1), (2, 2), vec![AnyChannel::new("G", FlatSamples::F32(vec![1.0, 2.0, 3.0, 4.0]))])], display);
        assert_eq!(read_all(&off).unwrap().get("G").unwrap(), [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]);
        // Entirely outside: all fill.
        let away = file(vec![part((-5, 0), (2, 2), vec![AnyChannel::new("G", FlatSamples::F32(vec![1.0; 4]))])], display);
        assert_eq!(read_all(&away).unwrap().get("G").unwrap(), [0.0; 6]);
    }

    /// A header asking for more plane memory than one decode may allocate (16384² display
    /// window, 40 channels: 43 GB) is refused with a reason before anything is allocated.
    #[test]
    fn a_header_asking_for_too_much_memory_is_refused() {
        use exr::prelude::*;
        let list: Vec<AnyChannel<FlatSamples>> = (0..40).map(|i| AnyChannel::new(format!("pass{i:02}.Y").as_str(), FlatSamples::F32(vec![0.5]))).collect();
        let layer = Layer::new((1, 1), LayerAttributes::default(), Encoding::FAST_LOSSLESS, AnyChannels::sort(list.into()));
        let bytes = file(vec![layer], IntegerBounds::new((0, 0), (16384, 16384)));
        match decode(&bytes, &|_| true) {
            Err(Refused::TooLarge(why)) => assert!(why.contains("16384×16384") && why.contains("GB"), "{why}"),
            Err(Refused::Unreadable) => panic!("readable"),
            Ok(_) => panic!("refused"),
        }
        assert!(read_all(&bytes).is_none());
    }

    /// Channels within the limit whose memory can't be had are refused with a reason; the
    /// plane was an infallible allocation that aborted the app.
    #[test]
    fn channels_whose_memory_cannot_be_had_are_refused() {
        use exr::prelude::*;
        let layer = Layer::new(
            (1, 1),
            LayerAttributes::default(),
            Encoding::FAST_LOSSLESS,
            AnyChannels::sort(vec![AnyChannel::new("Y", FlatSamples::F32(vec![0.5]))].into()),
        );
        let bytes = file(vec![layer], IntegerBounds::new((0, 0), (8192, 8192)));
        effectcraft_raster::set_fallible_limit(Some(200 << 20));
        let refused = decode(&bytes, &|_| true);
        effectcraft_raster::set_fallible_limit(None);
        match refused {
            Err(Refused::TooLarge(why)) => assert!(why.contains("8192×8192") && why.contains("free"), "{why}"),
            Err(Refused::Unreadable) => panic!("readable"),
            Ok(_) => panic!("refused"),
        }
        assert_eq!(decode(&bytes, &|_| true).map(|c| (c.width, c.height)).ok(), Some((8192, 8192)));
    }

    /// The picture of a multi-layer file is decoded of the picture's own channels: a broken or
    /// unrelated layer doesn't matter, and only those planes are kept.
    #[test]
    fn a_layered_picture_decodes_only_its_channels() {
        use effectcraft_project::Footage;
        use effectcraft_render::FloatCurve;
        use exr::prelude::*;
        let ch = |n: &str, v: f32| AnyChannel::new(n, FlatSamples::F32(vec![v; 8]));
        let channels = AnyChannels::sort(vec![ch("Image.R", 0.5), ch("Image.G", 0.5), ch("Image.B", 0.5), ch("depth.Z", 3.0)].into());
        let bytes = file(vec![Layer::new((4, 2), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels)], IntegerBounds::from_dimensions((4, 2)));
        let (planes, rgb, a) = picture_only(&bytes).unwrap();
        assert_eq!(planes.names(), ["Image.B", "Image.G", "Image.R"]);
        assert_eq!(rgb, ["Image.R", "Image.G", "Image.B"].map(String::from));
        assert_eq!(a, None);
        let op = AlphaOp::of(&Footage::default(), FloatCurve::Linear);
        let img = layered_picture(&bytes, op).unwrap();
        assert_eq!(img.get(1, 1), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(layered_picture(b"not an exr", op).err(), Some(None));
    }

    /// One pixel of data in a 60000² display window is refused, not allocated per channel.
    #[test]
    fn a_huge_display_window_is_refused_not_allocated() {
        use exr::prelude::*;
        let channels = AnyChannels::sort(vec![AnyChannel::new("R", FlatSamples::F32(vec![0.5]))].into());
        let mut image = Image::from_layer(Layer::new((1, 1), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels));
        image.attributes.display_window = IntegerBounds::new((0, 0), (60000, 60000));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        assert!(read_all(&bytes.into_inner()).is_none());
    }

    #[test]
    fn layered_exr_without_an_unnamed_rgb_layer_imports() {
        use exr::prelude::*;
        let (w, h) = (4usize, 2usize);
        let ch = |n: &str, v: f32| AnyChannel::new(n, FlatSamples::F32(vec![v; w * h]));
        let channels = AnyChannels::sort(vec![ch("diffuse.R", 1.0), ch("diffuse.G", 0.2), ch("diffuse.B", 0.0), ch("depth.Z", 7.0)].into());
        let image = Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let b: std::sync::Arc<[u8]> = bytes.into_inner().into();
        let f = crate::probe_bytes("/layers.exr", b.clone()).unwrap();
        assert_eq!((f.width, f.height, f.alpha), (4, 2, effectcraft_project::AlphaMode::Ignore));
        let pool = crate::MediaPool::new();
        pool.add_bytes("/layers.exr", b.clone());
        let px = pool.frame_at(&f, effectcraft_time::Tick::ZERO).unwrap().get(1, 1);
        assert!((px[0] - 1.0).abs() < 1e-4 && px[1] > 0.3 && px[1] < 0.6 && px[2] < 1e-4 && px[3] == 1.0, "diffuse, sRGB-encoded: {px:?}");
        let aux = read_all(&b).unwrap();
        assert_eq!(aux.layers(), ["depth", "diffuse"]);
        assert_eq!(aux.layer_rgba("diffuse"), ["diffuse.R", "diffuse.G", "diffuse.B", ""].map(String::from));
    }

    /// Blender 5 writes one part per pass, its channels keeping the full pass name
    /// (`ViewLayer.Depth.Z` in part `ViewLayer.Depth`); the name was doubled and the depth and
    /// Cryptomatte ranks were not found.
    #[test]
    fn part_name_is_not_doubled_when_channels_carry_it() {
        assert_eq!(channel_name(Some("ViewLayer.Depth"), "ViewLayer.Depth.Z"), "ViewLayer.Depth.Z");
        assert_eq!(channel_name(Some("depth"), "Z"), "depth.Z");
        assert_eq!(channel_name(Some("depth"), "depthZ"), "depth.depthZ");
        assert_eq!(channel_name(None, "R"), "R");
        assert_eq!(channel_name(None, "ViewLayer.Depth.Z"), "ViewLayer.Depth.Z");
    }

    #[test]
    fn blender5_multipart_file_keeps_pass_names() {
        use exr::prelude::*;
        let (w, h) = (2usize, 2usize);
        let part = |name: &str, chans: &[&str], v: f32| {
            let list: Vec<AnyChannel<FlatSamples>> = chans.iter().map(|c| AnyChannel::new(*c, FlatSamples::F32(vec![v; w * h]))).collect();
            Layer::new((w, h), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, AnyChannels::sort(list.into()))
        };
        let layers =
            vec![part("ViewLayer.Depth", &["ViewLayer.Depth.Z"], 4.0), part("ViewLayer.Combined", &["ViewLayer.Combined.R", "ViewLayer.Combined.G"], 0.5)];
        let image = Image::from_layers(ImageAttributes::with_size((w, h)), layers);
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let aux = read_all(bytes.get_ref()).unwrap();
        assert_eq!(aux.get("ViewLayer.Depth.Z").unwrap(), [4.0; 4].as_slice());
        assert!(aux.get("ViewLayer.Depth.ViewLayer.Depth.Z").is_none());
        assert!(aux.get("ViewLayer.Combined.R").is_some());
    }

    /// Straight RGBA of [`layered_image`] at pixel 0 for a file of single-value channels.
    fn picture<S: AsRef<str>>(channels: &[(S, f32)]) -> Vec<f32> {
        use exr::prelude::*;
        let (w, h) = (2usize, 2usize);
        let list: Vec<AnyChannel<FlatSamples>> = channels.iter().map(|(n, v)| AnyChannel::new(n.as_ref(), FlatSamples::F32(vec![*v; w * h]))).collect();
        let image = Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, AnyChannels::sort(list.into())));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        let img = layered_image(bytes.get_ref()).unwrap().to_rgba32f();
        img.get_pixel(0, 0).0.to_vec()
    }

    /// A Blender compositor File Output (multilayer) names its beauty pass `Image`, and its
    /// Cryptomatte layers (lowercase `r, g, b, a`) sort first. The picture was CryptoMaterial00;
    /// it is the Image layer, and data passes are never the picture.
    #[test]
    fn layered_exr_shows_the_beauty_pass_not_cryptomatte() {
        let mut blender = vec![];
        for layer in ["CryptoMaterial00", "CryptoMaterial01", "CryptoMaterial02"] {
            blender.extend(["r", "g", "b", "a"].map(|c| (format!("{layer}.{c}"), 0.9)));
        }
        for (layer, v) in [("GlossCol", 0.3), ("GlossDir", 0.4), ("Image", 0.5), ("VolDir", 0.6)] {
            blender.extend(["R", "G", "B", "A"].map(|c| (format!("{layer}.{c}"), v)));
        }
        blender.push(("Mist.Z".into(), 0.7));
        assert_eq!(picture(&blender), [0.5; 4], "the Image layer");
        // Blender's render-layer names and Nuke's beauty.
        assert_eq!(
            picture(&[
                ("ViewLayer.CryptoObject00.r", 0.9),
                ("ViewLayer.CryptoObject00.g", 0.9),
                ("ViewLayer.CryptoObject00.b", 0.9),
                ("ViewLayer.Combined.R", 0.2),
                ("ViewLayer.Combined.G", 0.2),
                ("ViewLayer.Combined.B", 0.2)
            ]),
            [0.2, 0.2, 0.2, 1.0]
        );
        // No beauty name: the first colour layer that isn't a data pass.
        let no_beauty: Vec<(String, f32)> = blender.iter().filter(|(n, _)| !n.starts_with("Image")).cloned().collect();
        assert_eq!(picture(&no_beauty), [0.3; 4], "GlossCol, not Cryptomatte");
        // Only data and a grey pass: the grey pass, not depth.
        assert_eq!(picture(&[("Depth.Z", 9.0), ("AO.Y", 0.25)]), [0.25, 0.25, 0.25, 1.0]);
    }
}
