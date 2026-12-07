// dense.hlsl -- a qwen2 / qwen3 / llama model's decode on Direct3D 11 (cs_5_0), for d3d-dense.lisp.
//
// Every buffer is raw (a RWByteAddressBuffer at uN or a ByteAddressBuffer at tN), addressed in bytes.  The kernels
// follow the CPU path's arithmetic (model.lisp, tensor.lisp) step for step: activations quantized to Q8_0 as ggml
// does (d = amax/127 stored as a half, q = round-half-even(x / d) with the unrounded d), a product summed per block
// in integers and scaled in floats, RMS norms, RoPE from the CPU's own table of cos and sin, softmax with exp in
// floats.  Sums the CPU takes in double are floats here: the logits differ in their last bits, not in their order.
//
// The constants: one cbuffer at b0, sixteen 32-bit slots whose meaning each kernel gives.

cbuffer P : register(b0) { uint4 c0; uint4 c1; uint4 c2; uint4 c3; };

RWByteAddressBuffer u0 : register(u0);
RWByteAddressBuffer u1 : register(u1);
RWByteAddressBuffer u2 : register(u2);
RWByteAddressBuffer u3 : register(u3);
RWByteAddressBuffer u4 : register(u4);
RWByteAddressBuffer u5 : register(u5);

float ld(RWByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4)); }
void st(RWByteAddressBuffer b, uint i, float v) { b.Store(i * 4, asuint(v)); }

// the 4 bytes at byte offset OFF, which need not be aligned
uint load_any(RWByteAddressBuffer b, uint off) {
  uint a = off & ~3u, s = (off & 3u) * 8u;
  if (s == 0) return b.Load(a);
  return (b.Load(a) >> s) | (b.Load(a + 4) << (32u - s));
}

int sx8(uint w, uint k) { return ((int)(w << (24u - 8u * k))) >> 24; }   // byte K of W, sign-extended

// --- Q8_0 matrices: the file's 34-byte blocks (a half scale, 32 int8s) are split once, as they arrive, into a
// row-major array of int8s (4-byte aligned) and one of float scales.
// u0 the file's blocks, u1 int8s out, u2 scales out.  c0.x blocks.  Two dimensions of groups (65535 at most each).
[numthreads(64, 1, 1)]
void repack_q8(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint b = (g.y * 32768u + g.x) * 64u + t.x;
  if (b >= c0.x) return;
  uint src = b * 34u;
  st(u2, b, f16tof32(load_any(u0, src) & 0xFFFFu));
  [unroll] for (uint j = 0; j < 8; j++) u1.Store(b * 32u + 4u * j, load_any(u0, src + 2u + 4u * j));
}

// --- one row of a Q8_0 matrix as floats: the token's embedding.
// u0 int8s, u1 scales (the row's chunk), u2 x out.  c0.x row in the chunk, c0.y cols, c0.z where in x (elements).
[numthreads(64, 1, 1)]
void embed_q8(uint3 id : SV_DispatchThreadID) {
  uint i = id.x;
  if (i >= c0.y) return;
  uint e = c0.x * c0.y + i;
  st(u2, c0.z + i, (float)sx8(u0.Load(e & ~3u), e & 3u) * ld(u1, e / 32u));
}

// --- RMS norm: out = x * (1/sqrt(mean(x^2) + eps)) * w, over C0.Y groups of C0.X elements (a head each, or one).
// u0 x, u1 w, u2 out.  c0.x n, c0.y groups, c0.z eps bits, c0.w offset of x and out (elements).
groupshared float red[256];
[numthreads(256, 1, 1)]
void rmsnorm(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint n = c0.x, o = c0.w + g.x * n;
  float s = 0;
  for (uint i = t.x; i < n; i += 256u) { float v = ld(u0, o + i); s += v * v; }
  red[t.x] = s;
  GroupMemoryBarrierWithGroupSync();
  for (uint k = 128u; k > 0; k >>= 1) {
    if (t.x < k) red[t.x] += red[t.x + k];
    GroupMemoryBarrierWithGroupSync();
  }
  float scale = 1.0f / sqrt(red[0] / (float)n + asfloat(c0.z));
  for (uint j = t.x; j < n; j += 256u) st(u2, o + j, (ld(u0, o + j) * scale) * ld(u1, j));
}

// --- activations to Q8_0: a thread a block of 32.
// u0 x, u1 int8s out, u2 scales out.  c0.x blocks, c0.y where in x they start (elements).
[numthreads(64, 1, 1)]
void quantize_q8(uint3 id : SV_DispatchThreadID) {
  uint b = id.x, xo = c0.y + b * 32u;
  if (b >= c0.x) return;
  float amax = 0;
  for (uint j = 0; j < 32; j++) amax = max(amax, abs(ld(u0, xo + j)));
  float d = amax / 127.0f;
  float idv = d == 0 ? 0 : 1.0f / d;
  st(u2, b, f16tof32(f32tof16(d)));
  [unroll] for (uint w = 0; w < 8; w++) {
    uint word = 0;
    [unroll] for (uint k = 0; k < 4; k++) {
      int q = (int)round(ld(u0, xo + 4u * w + k) * idv);       // round: half to even
      word |= ((uint)q & 0xFFu) << (8u * k);
    }
    u1.Store(b * 32u + 4u * w, word);
  }
}

// --- Y = W X for a Q8_0 W and the Q8_0 activations of up to 8 tokens (a column of groups each 8): four threads a
// row (each a quarter of its blocks), sixteen rows a group; a weight word is read once for all the tokens.  A
// token's sums are taken in the same order however many there are.
// u0 W int8s, u1 W scales (a chunk of its rows), u2 X int8s, u3 X scales (a token's after another's), u4 Y (a
// token's row of c1.x after another's), u5 bias.  c0.x rows in the chunk, c0.y blocks a row, c0.z flags: 1 add the
// bias, 2 add into Y (a residual); c0.w the chunk's first row; c1.x Y's row length, c1.y tokens.
groupshared float part[64 * 8];
[numthreads(64, 1, 1)]
void matmul_q8(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint row = g.x * 16u + t.x / 4u, lane = t.x & 3u;
  uint nb = c0.y, t0 = g.y * 8u, nt = min(8u, c1.y - t0);
  float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
  if (row < c0.x) {
    for (uint b = lane; b < nb; b += 4u) {
      uint blk = row * nb + b, wb = blk * 32u;
      uint a[8];
      [unroll] for (uint w = 0; w < 8; w++) a[w] = u0.Load(wb + 4u * w);
      float dw = ld(u1, blk);
      for (uint j = 0; j < nt; j++) {
        uint xb = ((t0 + j) * nb + b) * 32u;
        int isum = 0;
        [unroll] for (uint w2 = 0; w2 < 8; w2++) {
          uint x = u2.Load(xb + 4u * w2);
          [unroll] for (uint k = 0; k < 4; k++) isum += sx8(a[w2], k) * sx8(x, k);
        }
        acc[j] += (float)isum * (dw * ld(u3, (t0 + j) * nb + b));
      }
    }
  }
  [unroll] for (uint j2 = 0; j2 < 8; j2++) part[j2 * 64u + t.x] = acc[j2];
  GroupMemoryBarrierWithGroupSync();
  if (lane == 0 && row < c0.x) {
    for (uint j3 = 0; j3 < nt; j3++) {
      uint p = j3 * 64u + t.x;
      float y = (part[p] + part[p + 1]) + (part[p + 2] + part[p + 3]);
      uint oi = (t0 + j3) * c1.x + c0.w + row;
      if (c0.z & 1u) y += ld(u5, c0.w + row);
      if (c0.z & 2u) y += ld(u4, oi);
      st(u4, oi, y);
    }
  }
}

// --- y = W x for one token (MATMUL_Q8's sums for one, without its tiles: faster for one): four threads a row (each a quarter of its blocks), sixteen rows a group.
// u0 W int8s, u1 W scales (a chunk of its rows), u2 x int8s, u3 x scales, u4 y, u5 bias.  c0.x rows in the chunk,
// c0.y blocks a row, c0.z flags: 1 add the bias, 2 add into y (a residual); c0.w the chunk's first row.
// Two dimensions of groups when there are more than 32768.
[numthreads(64, 1, 1)]
void matvec_q8(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint row = (g.y * 32768u + g.x) * 16u + t.x / 4u, lane = t.x & 3u;
  uint nb = c0.y;
  float acc = 0;
  if (row < c0.x) {
    for (uint b = lane; b < nb; b += 4u) {
      uint blk = row * nb + b, wb = blk * 32u, xb = b * 32u;
      int isum = 0;
      [unroll] for (uint w = 0; w < 8; w++) {
        uint a = u0.Load(wb + 4u * w), x = u2.Load(xb + 4u * w);
        [unroll] for (uint k = 0; k < 4; k++) isum += sx8(a, k) * sx8(x, k);
      }
      acc += (float)isum * (ld(u1, blk) * ld(u3, b));
    }
  }
  part[t.x] = acc;
  GroupMemoryBarrierWithGroupSync();
  if (lane == 0 && row < c0.x) {
    float y = (part[t.x] + part[t.x + 1]) + (part[t.x + 2] + part[t.x + 3]);
    uint oi = c0.w + row;
    if (c0.z & 1u) y += ld(u5, oi);
    if (c0.z & 2u) y += ld(u4, oi);
    st(u4, oi, y);
  }
}

// --- RoPE on Q's and K's heads, from the CPU's table, then K and V into the cache at the position: a group a head
// (Q's, then K's) of a token (g.y), the tokens at positions c0.w, c0.w+1, ...
// u0 q, u1 k, u2 v (a token's after another's), u3 K cache, u4 V cache, u5 the table (a token's cos then sin,
// head-dim/2 each, after another's).  c0.x head dim, c0.y Q heads, c0.z KV heads, c0.w the first position; c1.x neox.
[numthreads(64, 1, 1)]
void rope_store(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint hd = c0.x, half = hd / 2u, h = g.x, kvd = c0.z * hd, tok = g.y, pos = c0.w + tok;
  bool isq = h < c0.y;
  uint o = (isq ? h : h - c0.y) * hd, to = tok * hd;
  uint qb = tok * c0.y * hd, kb = tok * kvd;
  for (uint i = t.x; i < half; i += 64u) {
    uint a = c1.x ? o + i : o + 2u * i, b = c1.x ? o + i + half : o + 2u * i + 1u;
    float c = ld(u5, to + i), s = ld(u5, to + half + i);
    if (isq) {
      float x0 = ld(u0, qb + a), x1 = ld(u0, qb + b);
      st(u0, qb + a, x0 * c - x1 * s); st(u0, qb + b, x0 * s + x1 * c);
    } else {
      float x0 = ld(u1, kb + a), x1 = ld(u1, kb + b);
      float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
      st(u3, pos * kvd + a, r0); st(u3, pos * kvd + b, r1);
      st(u4, pos * kvd + a, ld(u2, kb + a)); st(u4, pos * kvd + b, ld(u2, kb + b));
    }
  }
}

// --- attention: a group a query head (g.x) of a token (g.y), which sees c0.w + g.y positions (causal).  Scores
// into a scratch row, softmax, then V weighted.
// u0 q, u3 out (a token's after another's), u1 K cache, u2 V cache, u4 scores scratch (tokens x heads x context).
// c0.x head dim, c0.y Q heads per KV head, c0.z KV heads, c0.w the first token's positions (pos+1); c1.x context,
// c1.y scale bits.
[numthreads(64, 1, 1)]
void attention(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
  uint hd = c0.x, h = g.x, n = c0.w + g.y, kvd = c0.z * hd, nh = c0.y * c0.z;
  uint ko = (h / c0.y) * hd, qo = (g.y * nh + h) * hd, so = (g.y * nh + h) * c1.x;
  float scale = asfloat(c1.y);
  float mx = -3.4e38f;
  for (uint p = t.x; p < n; p += 64u) {
    float s = 0;
    for (uint i = 0; i < hd; i++) s += ld(u1, p * kvd + ko + i) * ld(u0, qo + i);
    s *= scale;
    st(u4, so + p, s);
    mx = max(mx, s);
  }
  part[t.x] = mx;
  GroupMemoryBarrierWithGroupSync();
  for (uint k = 32u; k > 0; k >>= 1) {
    if (t.x < k) part[t.x] = max(part[t.x], part[t.x + k]);
    GroupMemoryBarrierWithGroupSync();
  }
  mx = part[0];
  GroupMemoryBarrierWithGroupSync();
  float sum = 0;
  for (uint q = t.x; q < n; q += 64u) { float e = exp(ld(u4, so + q) - mx); st(u4, so + q, e); sum += e; }
  part[t.x] = sum;
  GroupMemoryBarrierWithGroupSync();
  for (uint k2 = 32u; k2 > 0; k2 >>= 1) {
    if (t.x < k2) part[t.x] += part[t.x + k2];
    GroupMemoryBarrierWithGroupSync();
  }
  float inv = 1.0f / part[0];
  DeviceMemoryBarrierWithGroupSync();
  for (uint i2 = t.x; i2 < hd; i2 += 64u) {
    float a = 0;
    for (uint p2 = 0; p2 < n; p2++) a += ld(u4, so + p2) * ld(u2, p2 * kvd + ko + i2);
    st(u3, qo + i2, a * inv);
  }
}

// --- SwiGLU: a = silu(a) * b.  u0 a, u1 b.  c0.x n.
[numthreads(64, 1, 1)]
void swiglu(uint3 id : SV_DispatchThreadID) {
  uint i = id.x;
  if (i >= c0.x) return;
  float x = ld(u0, i);
  st(u0, i, (x / (1.0f + exp(-x))) * ld(u1, i));
}

// --- x += y.  u0 x, u1 y.  c0.x n.
[numthreads(64, 1, 1)]
void add(uint3 id : SV_DispatchThreadID) {
  uint i = id.x;
  if (i >= c0.x) return;
  st(u0, i, ld(u0, i) + ld(u1, i));
}
