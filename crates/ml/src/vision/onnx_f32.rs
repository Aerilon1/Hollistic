//! Hollistic: a float16 ONNX export as float32, for the processor.
//!
//! The downloads of the frame models are float16 (half the size, and what the graphics card runs).
//! ONNX Runtime's processor kernels are float32: it casts every operator's inputs and outputs, and
//! can't fold the constants or fuse the operators in between. Here the file itself is rewritten
//! before the session is built: weights, constants, casts and declared types. Values don't change
//! (every float16 is a float32); only the rounding between operators is finer.
//!
//! A small reader and writer of the protobuf wire format: fields it doesn't know are copied as they
//! are, so any export passes through. `None`: nothing to convert, or not a file it can read.

use half::f16;

const FLOAT: u64 = 1;
const FLOAT16: u64 = 10;

/// A field: its number, its bytes as they are in the file, and its value.
struct Field<'a> {
    number: u64,
    raw: &'a [u8],
    value: Value<'a>,
}

#[derive(Clone, Copy)]
enum Value<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    Other,
}

fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let x = *b.get(*at)?;
        *at += 1;
        v |= u64::from(x & 0x7f) << shift;
        if x & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

fn fields(b: &[u8]) -> Option<Vec<Field<'_>>> {
    let (mut at, mut out) = (0, vec![]);
    while at < b.len() {
        let start = at;
        let key = varint(b, &mut at)?;
        let value = match key & 7 {
            0 => Value::Int(varint(b, &mut at)?),
            1 => {
                at = at.checked_add(8)?;
                Value::Other
            }
            2 => {
                let n = usize::try_from(varint(b, &mut at)?).ok()?;
                let end = at.checked_add(n)?;
                let v = b.get(at..end)?;
                at = end;
                Value::Bytes(v)
            }
            5 => {
                at = at.checked_add(4)?;
                Value::Other
            }
            _ => return None,
        };
        out.push(Field { number: key >> 3, raw: b.get(start..at)?, value });
    }
    Some(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_int(out: &mut Vec<u8>, number: u64, v: u64) {
    put_varint(out, number << 3);
    put_varint(out, v);
}

fn put_bytes(out: &mut Vec<u8>, number: u64, v: &[u8]) {
    put_varint(out, (number << 3) | 2);
    put_varint(out, v.len() as u64);
    out.extend_from_slice(v);
}

/// `b` with every length-delimited field `f` knows replaced by what it makes of it.
fn rewrite(b: &[u8], f: &mut dyn FnMut(u64, &[u8]) -> Option<Option<Vec<u8>>>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(b.len());
    for x in fields(b)? {
        match x.value {
            Value::Bytes(v) => match f(x.number, v)? {
                Some(new) => put_bytes(&mut out, x.number, &new),
                None => out.extend_from_slice(x.raw),
            },
            _ => out.extend_from_slice(x.raw),
        }
    }
    Some(out)
}

/// A TensorProto: `data_type` 2, `int32_data` 5 (a float16's bits), `raw_data` 9.
fn tensor(b: &[u8], n: &mut usize) -> Option<Option<Vec<u8>>> {
    let all = fields(b)?;
    if !all.iter().any(|f| f.number == 2 && matches!(f.value, Value::Int(FLOAT16))) {
        return Some(None);
    }
    let (mut out, mut raw) = (vec![], Vec::<u8>::new());
    let mut push = |bits: u16| raw.extend_from_slice(&f16::from_bits(bits).to_f32().to_le_bytes());
    for f in &all {
        match (f.number, f.value) {
            (2, _) => put_int(&mut out, 2, FLOAT),
            (9, Value::Bytes(v)) => v.as_chunks::<2>().0.iter().for_each(|c| push(u16::from_le_bytes(*c))),
            (5, Value::Int(v)) => push(v as u16),
            (5, Value::Bytes(v)) => {
                let mut at = 0;
                while at < v.len() {
                    push(varint(v, &mut at)? as u16);
                }
            }
            // The weights are in another file: not one of ours.
            (13 | 14, _) => return None,
            _ => out.extend_from_slice(f.raw),
        }
    }
    put_bytes(&mut out, 9, &raw);
    *n += 1;
    Some(Some(out))
}

/// An AttributeProto: `name` 1, `i` 3, `t` 5, `g` 6, `tensors` 10, `graphs` 11.
fn attribute(b: &[u8], n: &mut usize) -> Option<Option<Vec<u8>>> {
    let all = fields(b)?;
    let is_type = all.iter().any(|f| f.number == 1 && matches!(f.value, Value::Bytes(b"to" | b"dtype")));
    let mut out = Vec::with_capacity(b.len());
    for f in &all {
        match (f.number, f.value) {
            (3, Value::Int(FLOAT16)) if is_type => {
                put_int(&mut out, 3, FLOAT);
                *n += 1;
            }
            (5 | 10, Value::Bytes(v)) => match tensor(v, n)? {
                Some(new) => put_bytes(&mut out, f.number, &new),
                None => out.extend_from_slice(f.raw),
            },
            (6 | 11, Value::Bytes(v)) => put_bytes(&mut out, f.number, &graph(v, n)?),
            _ => out.extend_from_slice(f.raw),
        }
    }
    Some(Some(out))
}

/// A ValueInfoProto: `type` 2 → `tensor_type` 1 → `elem_type` 1.
fn value_info(b: &[u8], n: &mut usize) -> Option<Option<Vec<u8>>> {
    rewrite(b, &mut |number, v| {
        if number != 2 {
            return Some(None);
        }
        rewrite(v, &mut |number, v| {
            if number != 1 {
                return Some(None);
            }
            let mut out = Vec::with_capacity(v.len());
            for f in fields(v)? {
                if f.number == 1 && matches!(f.value, Value::Int(FLOAT16)) {
                    put_int(&mut out, 1, FLOAT);
                    *n += 1;
                } else {
                    out.extend_from_slice(f.raw);
                }
            }
            Some(Some(out))
        })
        .map(Some)
    })
    .map(Some)
}

/// A GraphProto: `node` 1, `initializer` 5, `input` 11, `output` 12, `value_info` 13.
fn graph(b: &[u8], n: &mut usize) -> Option<Vec<u8>> {
    rewrite(b, &mut |number, v| match number {
        1 => rewrite(v, &mut |number, v| if number == 5 { attribute(v, n) } else { Some(None) }).map(Some),
        5 => tensor(v, n),
        11..=13 => value_info(v, n),
        _ => Some(None),
    })
}

/// The ONNX file `model` with its float16 values as float32 (see the module docs).
pub fn to_f32(model: &[u8]) -> Option<Vec<u8>> {
    let mut n = 0;
    // A ModelProto: `ir_version` 1 first, `graph` 7.
    if !fields(model)?.iter().any(|f| f.number == 7) {
        return None;
    }
    let out = rewrite(model, &mut |number, v| if number == 7 { graph(v, &mut n).map(Some) } else { Some(None) })?;
    (n > 0).then_some(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn msg(parts: &[(u64, &[u8])]) -> Vec<u8> {
        let mut o = vec![];
        parts.iter().for_each(|(n, v)| put_bytes(&mut o, *n, v));
        o
    }

    fn half_tensor(raw: bool) -> Vec<u8> {
        let mut t = vec![];
        put_int(&mut t, 1, 2);
        put_int(&mut t, 2, FLOAT16);
        put_bytes(&mut t, 8, b"w");
        let v = [f16::from_f32(1.5), f16::from_f32(-0.25)];
        if raw {
            put_bytes(&mut t, 9, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        } else {
            let mut p = vec![];
            v.iter().for_each(|x| put_varint(&mut p, u64::from(x.to_bits())));
            put_bytes(&mut t, 5, &p);
        }
        t
    }

    #[test]
    fn weights_casts_and_types_become_float32() {
        for raw in [true, false] {
            let mut cast = msg(&[(1, b"to")]);
            put_int(&mut cast, 3, FLOAT16);
            let mut elem = vec![];
            put_int(&mut elem, 1, FLOAT16);
            let input = msg(&[(1, b"x"), (2, &msg(&[(1, &elem)]))]);
            let g = msg(&[(1, &msg(&[(4, b"Cast"), (5, &cast)])), (5, &half_tensor(raw)), (11, &input)]);
            let mut model = vec![];
            put_int(&mut model, 1, 8);
            put_bytes(&mut model, 7, &g);
            let out = to_f32(&model).unwrap();
            assert!(to_f32(&out).is_none(), "nothing left to convert");
            let want: Vec<u8> = [1.5f32, -0.25].iter().flat_map(|x| x.to_le_bytes()).collect();
            assert!(out.windows(want.len()).any(|w| w == want), "the weights keep their values");
        }
    }

    #[test]
    fn a_float32_model_or_another_file_is_left_alone() {
        let mut t = vec![];
        put_int(&mut t, 2, FLOAT);
        assert!(to_f32(&msg(&[(7, &msg(&[(5, &t)]))])).is_none());
        assert!(to_f32(b"").is_none());
        assert!(to_f32(b"\x0f\xff\xff not a model").is_none());
    }
}
