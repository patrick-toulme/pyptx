# `pyptx.codecs`

> This page is generated from source docstrings and public symbols.

Host-side codecs for the packed FP4/FP8 formats.

The value tables are tuples indexed by code point, with ``math.nan``
at the codes that do not encode a number (e4m3 ``0x7F``/``0xFF``,
ue4m3 ``0x7F``).

Encoding semantics match the PTX instructions:

* Exact encoders (``encode_e2m1``, ``encode_ue4m3``) raise
  :class:`ValueError` unless the value is representable. ±0.0 map to
  their own code points (e2m1 0 and 8).
* ``*_rn`` encoders round to nearest, ties to the even mantissa code,
  clamp with satfinite semantics (beyond ±max they return ±max), and
  preserve the sign of zero: a tiny negative rounds to -0, never +0 —
  the hardware behavior the GPU tests pin. Inputs are snapped to f32
  first, matching the f32 operands the instructions take.
* ``encode_e2m1_rn`` raises on NaN input (PTX does not define
  NaN -> e2m1, so the caller decides); ``encode_e4m3_rn`` returns the
  canonical NaN code ``0x7F``.

## Public API

- [`E2M1_VALUES`](#e2m1-values)
- [`E4M3_VALUES`](#e4m3-values)
- [`UE4M3_VALUES`](#ue4m3-values)
- [`decode_e2m1`](#decode-e2m1)
- [`decode_e4m3`](#decode-e4m3)
- [`decode_ue4m3`](#decode-ue4m3)
- [`encode_e2m1`](#encode-e2m1)
- [`encode_e2m1_rn`](#encode-e2m1-rn)
- [`encode_e4m3_rn`](#encode-e4m3-rn)
- [`encode_ue4m3`](#encode-ue4m3)
- [`pack_e2m1_row`](#pack-e2m1-row)
- [`unpack_e2m1_row`](#unpack-e2m1-row)

<a id="e2m1-values"></a>

## `E2M1_VALUES`

- Kind: `namespace`

- Type: `tuple`

Built-in immutable sequence.

If no argument is given, the constructor returns an empty tuple.
If iterable is specified the tuple is initialized from iterable's items.

If the argument is a tuple, the return value is the same object.

### Members

#### `index`

- Kind: `attribute`

- Value: `<built-in method index of tuple object at 0x7fba5d7dfa00>`

Return first index of value.

Raises ValueError if the value is not present.

#### `count`

- Kind: `attribute`

- Value: `<built-in method count of tuple object at 0x7fba5d7dfa00>`

Return number of occurrences of value.

<a id="e4m3-values"></a>

## `E4M3_VALUES`

- Kind: `namespace`

- Type: `tuple`

Built-in immutable sequence.

If no argument is given, the constructor returns an empty tuple.
If iterable is specified the tuple is initialized from iterable's items.

If the argument is a tuple, the return value is the same object.

### Members

#### `index`

- Kind: `attribute`

- Value: `<built-in method index of tuple object at 0x5562ac422a30>`

Return first index of value.

Raises ValueError if the value is not present.

#### `count`

- Kind: `attribute`

- Value: `<built-in method count of tuple object at 0x5562ac422a30>`

Return number of occurrences of value.

<a id="ue4m3-values"></a>

## `UE4M3_VALUES`

- Kind: `namespace`

- Type: `tuple`

Built-in immutable sequence.

If no argument is given, the constructor returns an empty tuple.
If iterable is specified the tuple is initialized from iterable's items.

If the argument is a tuple, the return value is the same object.

### Members

#### `index`

- Kind: `attribute`

- Value: `<built-in method index of tuple object at 0x5562ac453bc0>`

Return first index of value.

Raises ValueError if the value is not present.

#### `count`

- Kind: `attribute`

- Value: `<built-in method count of tuple object at 0x5562ac453bc0>`

Return number of occurrences of value.

<a id="decode-e2m1"></a>

## `decode_e2m1`

- Kind: `function`

```python
decode_e2m1(code: 'int') -> 'float'
```

The e2m1 value of ``code`` (0-15); NaN codes stay NaN.

<a id="decode-e4m3"></a>

## `decode_e4m3`

- Kind: `function`

```python
decode_e4m3(code: 'int') -> 'float'
```

The e4m3 value of ``code`` (0-255); 0x7F/0xFF are NaN.

<a id="decode-ue4m3"></a>

## `decode_ue4m3`

- Kind: `function`

```python
decode_ue4m3(code: 'int') -> 'float'
```

The ue4m3 value of ``code`` (0-127); 0x7F is NaN.

<a id="encode-e2m1"></a>

## `encode_e2m1`

- Kind: `function`

```python
encode_e2m1(v: 'float') -> 'int'
```

Exact e2m1 code for ``v``; raises on unrepresentable values.

<a id="encode-e2m1-rn"></a>

## `encode_e2m1_rn`

- Kind: `function`

```python
encode_e2m1_rn(v: 'float') -> 'int'
```

rn/satfinite encode to e2m1 (clamps at ±6); raises on NaN input.

<a id="encode-e4m3-rn"></a>

## `encode_e4m3_rn`

- Kind: `function`

```python
encode_e4m3_rn(v: 'float') -> 'int'
```

rn/satfinite encode to e4m3 (clamps at ±448); NaN input -> 0x7F.

<a id="encode-ue4m3"></a>

## `encode_ue4m3`

- Kind: `function`

```python
encode_ue4m3(v: 'float') -> 'int'
```

Exact ue4m3 code for ``v``; raises on unrepresentable values.

<a id="pack-e2m1-row"></a>

## `pack_e2m1_row`

- Kind: `function`

```python
pack_e2m1_row(values) -> 'bytes'
```

Pack an even-length sequence of e2m1 values into bytes.

Byte ``j`` holds element ``2j`` in the low nibble and ``2j + 1``
in the high nibble — the little-endian FP4 order of the mma
fragments and of ``cvt.rn.satfinite.e2m1x2``.

<a id="unpack-e2m1-row"></a>

## `unpack_e2m1_row`

- Kind: `function`

```python
unpack_e2m1_row(data) -> 'tuple[float, ...]'
```

Inverse of :func:`pack_e2m1_row`: bytes -> interleaved e2m1 values.
