var ASKCE = (function () {
  'use strict';
  var B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  var M = null;

  /* ---- base64 -> bytes ---- */
  function b64decode(s) {
    var n = s.length, i, lut = [], a, b, c, e, o = 0, quads, out, q, buf = 0, bits = 0, v, ch;
    for (i = 0; i < 256; i++) lut.push(-1);
    for (i = 0; i < 64; i++) lut[B64.charCodeAt(i)] = i;
    out = new Uint8Array(Math.floor(n * 3 / 4) + 3);
    if (n >= 8 && (n & 3) === 0) {
      quads = (n >> 2) - 1;
      for (i = 0; i < quads; i++) {
        q = i << 2;
        a = lut[s.charCodeAt(q) & 255]; b = lut[s.charCodeAt(q + 1) & 255];
        c = lut[s.charCodeAt(q + 2) & 255]; e = lut[s.charCodeAt(q + 3) & 255];
        if ((a | b | c | e) < 0) { o = -1; break; }
        out[o++] = (a << 2) | (b >> 4); out[o++] = ((b & 15) << 4) | (c >> 2); out[o++] = ((c & 3) << 6) | e;
      }
      if (o >= 0) { i = quads * 4; } else { o = 0; i = 0; }
    } else { i = 0; }
    for (; i < n; i++) {                                   /* tail, padding, or a forgiving slow pass */
      ch = s.charCodeAt(i);
      if (ch === 61) break;
      v = ch < 256 ? lut[ch] : -1;
      if (v < 0) continue;
      buf = ((buf << 6) | v) & 0xffffff; bits += 6;
      if (bits >= 8) { bits -= 8; out[o++] = (buf >> bits) & 255; }
    }
    return out.subarray(0, o);
  }

  function u32(b, p) { return (b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)) >>> 0; }
  function ascii(b, p, n) {
    var s = '', i, CH = 4096, parts = [];
    for (i = 0; i < n; i += CH) parts.push(String.fromCharCode.apply(null, b.subarray(p + i, p + Math.min(n, i + CH))));
    return parts.join('');
  }
  function utf8(b, p, n) {                                 /* vocab is almost all ASCII; decode the rest by hand */
    var out = [], i = p, end = p + n, c, c2, c3, c4, cp, CH = 2048, cur = [];
    while (i < end) {
      c = b[i++];
      if (c < 128) cp = c;
      else if (c < 224) { c2 = b[i++]; cp = ((c & 31) << 6) | (c2 & 63); }
      else if (c < 240) { c2 = b[i++]; c3 = b[i++]; cp = ((c & 15) << 12) | ((c2 & 63) << 6) | (c3 & 63); }
      else { c2 = b[i++]; c3 = b[i++]; c4 = b[i++]; cp = ((c & 7) << 18) | ((c2 & 63) << 12) | ((c3 & 63) << 6) | (c4 & 63); }
      if (cp > 65535) { cp -= 65536; cur.push(55296 + (cp >> 10), 56320 + (cp & 1023)); } else cur.push(cp);
      if (cur.length >= CH) { out.push(String.fromCharCode.apply(null, cur)); cur = []; }
    }
    out.push(String.fromCharCode.apply(null, cur));
    return out.join('');
  }

  function init(b64) {
    if (M) return M;
    if (typeof Float64Array === 'undefined' || typeof Int8Array === 'undefined') throw new Error('typed arrays missing');
    var b = b64decode(b64), p = 4, hl, H, vl, vocab, W = {}, i, t, n, rows, cols, ab, sc;
    if (ascii(b, 0, 4) !== 'ACE1') throw new Error('bad model blob');
    hl = u32(b, p); p += 4; H = JSON.parse(ascii(b, p, hl)); p += hl;
    vl = u32(b, p); p += 4; vocab = utf8(b, p, vl).split('\n'); p += vl;
    var stoi = {};
    for (i = 0; i < vocab.length; i++) stoi[vocab[i]] = i;
    for (i = 0; i < H.tensors.length; i++) {
      t = H.tensors[i];
      if (t.kind === 'f32') {
        n = 1; for (var d = 0; d < t.shape.length; d++) n *= t.shape[d];
        ab = b.buffer.slice(b.byteOffset + p, b.byteOffset + p + 4 * n); p += 4 * n;
        W[t.name] = new Float32Array(ab);
      } else {
        rows = t.shape[0]; cols = t.shape[1];
        W[t.name] = { q: new Int8Array(b.buffer, b.byteOffset + p, rows * cols), rows: rows, cols: cols }; p += rows * cols;
        ab = b.buffer.slice(b.byteOffset + p, b.byteOffset + p + 4 * rows); p += 4 * rows;
        W[t.name].s = new Float32Array(ab);
      }
    }
    for (i = 0; i < H.tensors.length; i++) {
      t = H.tensors[i];
      if (t.kind === 'q8' && t.name !== 'word' && t.name !== 'pos') {
        var Wm = W[t.name], f = new Float64Array(Wm.rows * Wm.cols), r2, c2;
        for (r2 = 0; r2 < Wm.rows; r2++) for (c2 = 0; c2 < Wm.cols; c2++) f[r2 * Wm.cols + c2] = Wm.q[r2 * Wm.cols + c2] * Wm.s[r2];
        W[t.name] = { f: f, rows: Wm.rows, cols: Wm.cols };
      }
    }
    M = { H: H, W: W, vocab: vocab, stoi: stoi, hid: H.hidden, heads: H.heads, ff: H.ff, L: H.layers, eps: H.eps };
    return M;
  }

  /* ---- BERT uncased WordPiece ---- */
  function isPunct(c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) ||
      c === 161 || c === 167 || c === 171 || c === 182 || c === 183 || c === 187 || c === 191 ||
      (c >= 0x2010 && c <= 0x2027) || (c >= 0x2030 && c <= 0x205e && c !== 0x2044 && c !== 0x2052) || (c >= 0x3001 && c <= 0x3003) ||
      (c >= 0x3008 && c <= 0x3011) || c === 0xff01 || c === 0xff0c || c === 0xff0e || c === 0xff1f;
  }
  function isCJK(c) {
    return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) ||
      (c >= 0x2a700 && c <= 0x2ebef) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);
  }
  function basic(text) {
    var out = [], cur = '', i, c, ch, s;
    s = String(text);
    if (s.normalize) s = s.normalize('NFC');
    var cleaned = '';
    for (i = 0; i < s.length; i++) {                        /* clean: drop control chars, any whitespace becomes a space */
      c = s.charCodeAt(i); ch = s.charAt(i);
      if (c === 0 || c === 0xfffd) continue;
      if (c === 9 || c === 10 || c === 13 || c === 32 || c === 160 || c === 0x1680 || (c >= 0x2000 && c <= 0x200a) || c === 0x202f || c === 0x205f || c === 0x3000) cleaned += ' ';
      else if (c < 32 || (c >= 127 && c < 160)) continue;
      else if (isCJK(c)) cleaned += ' ' + ch + ' ';
      else cleaned += ch;
    }
    cleaned = cleaned.toLowerCase();
    if (cleaned.normalize) cleaned = cleaned.normalize('NFD').replace(/[\u0300-\u036f\u3099\u309a\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff]/g, '');
    for (i = 0; i < cleaned.length; i++) {
      c = cleaned.charCodeAt(i); ch = cleaned.charAt(i);
      if (c === 32) { if (cur) { out.push(cur); cur = ''; } }
      else if (isPunct(c)) { if (cur) { out.push(cur); cur = ''; } out.push(ch); }
      else cur += ch;
    }
    if (cur) out.push(cur);
    return out;
  }
  function wordpiece(m, w) {
    var ids = [], start = 0, end, cur, sub;
    if (w.length > 100) return [m.H.unk];
    while (start < w.length) {
      end = w.length; cur = -1;
      while (start < end) {
        sub = w.substring(start, end); if (start > 0) sub = '##' + sub;
        if (m.stoi.hasOwnProperty(sub)) { cur = m.stoi[sub]; break; }
        end--;
      }
      if (cur < 0) return [m.H.unk];
      ids.push(cur); start = end;
    }
    return ids;
  }
  function tokenize(m, text) {
    var ws = basic(text), out = [], i, j, p;
    for (i = 0; i < ws.length; i++) { p = wordpiece(m, ws[i]); for (j = 0; j < p.length; j++) out.push(p[j]); }
    return out;
  }
  function pairIds(m, q, s, maxLen) {
    var a = tokenize(m, q), b = tokenize(m, s), ids = [m.H.cls], tt = [0], i;
    while (a.length + b.length + 3 > maxLen) { if (b.length > a.length) b.pop(); else a.pop(); }   /* longest_first */
    for (i = 0; i < a.length; i++) { ids.push(a[i]); tt.push(0); }
    ids.push(m.H.sep); tt.push(0);
    for (i = 0; i < b.length; i++) { ids.push(b[i]); tt.push(1); }
    ids.push(m.H.sep); tt.push(1);
    return { ids: ids, tt: tt };
  }

  /* ---- forward pass ---- */
  function erf(x) {                                          /* Abramowitz-Stegun 7.1.26, |error| < 1.5e-7 */
    var sg = x < 0 ? -1 : 1, t, y;
    x = Math.abs(x); t = 1 / (1 + 0.3275911 * x);
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return sg * y;
  }
  function mv(Wm, bias, x, out) {                            /* out = W . x + bias (W was dequantised from int8 at load) */
    var rows = Wm.rows, cols = Wm.cols, f = Wm.f, r, c, o, acc, acc2, acc3, acc4;
    for (r = 0; r < rows; r++) {
      o = r * cols; acc = 0; acc2 = 0; acc3 = 0; acc4 = 0;
      for (c = 0; c + 3 < cols; c += 4) {
        acc += f[o + c] * x[c]; acc2 += f[o + c + 1] * x[c + 1]; acc3 += f[o + c + 2] * x[c + 2]; acc4 += f[o + c + 3] * x[c + 3];
      }
      for (; c < cols; c++) acc += f[o + c] * x[c];
      out[r] = acc + acc2 + acc3 + acc4 + (bias ? bias[r] : 0);
    }
  }
  function layerNorm(x, w, b, eps, n) {
    var mean = 0, v = 0, i, d, inv;
    for (i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (i = 0; i < n; i++) { d = x[i] - mean; v += d * d; }
    inv = 1 / Math.sqrt(v / n + eps);
    for (i = 0; i < n; i++) x[i] = (x[i] - mean) * inv * w[i] + b[i];
  }

  function forward(m, ids, tt) {
    var W = m.W, H = m.hid, T = ids.length, NH = m.heads, DH = H / NH, FF = m.ff, eps = m.eps;
    var x = [], q = [], k = [], v = [], ctx = [], tmp = new Float64Array(H), tmpf = new Float64Array(FF), t, i, j, l, h, r, we = W.word, pe = W.pos, te = W.type;
    for (t = 0; t < T; t++) {
      var row = new Float64Array(H), ws = we.s[ids[t]], ps = pe.s[t], wo = ids[t] * H, po = t * H, to = tt[t] * H;
      for (i = 0; i < H; i++) row[i] = we.q[wo + i] * ws + pe.q[po + i] * ps + te[to + i];
      layerNorm(row, W.emb_ln_w, W.emb_ln_b, eps, H);
      x.push(row); q.push(new Float64Array(H)); k.push(new Float64Array(H)); v.push(new Float64Array(H)); ctx.push(new Float64Array(H));
    }
    var sc = new Float64Array(T), scale = 1 / Math.sqrt(DH), mx, sum, a;
    for (l = 0; l < m.L; l++) {
      var P = 'l' + l + '_';
      for (t = 0; t < T; t++) { mv(W[P + 'q_w'], W[P + 'q_b'], x[t], q[t]); mv(W[P + 'k_w'], W[P + 'k_b'], x[t], k[t]); mv(W[P + 'v_w'], W[P + 'v_b'], x[t], v[t]); }
      for (h = 0; h < NH; h++) {
        var ho = h * DH;
        for (t = 0; t < T; t++) {
          mx = -1e30;
          for (j = 0; j < T; j++) {
            a = 0; for (i = 0; i < DH; i++) a += q[t][ho + i] * k[j][ho + i];
            a *= scale; sc[j] = a; if (a > mx) mx = a;
          }
          sum = 0; for (j = 0; j < T; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
          for (i = 0; i < DH; i++) {
            a = 0; for (j = 0; j < T; j++) a += sc[j] * v[j][ho + i];
            ctx[t][ho + i] = a / sum;
          }
        }
      }
      for (t = 0; t < T; t++) {
        mv(W[P + 'o_w'], W[P + 'o_b'], ctx[t], tmp);
        for (i = 0; i < H; i++) x[t][i] += tmp[i];
        layerNorm(x[t], W[P + 'ln1_w'], W[P + 'ln1_b'], eps, H);
        mv(W[P + 'i_w'], W[P + 'i_b'], x[t], tmpf);
        for (r = 0; r < FF; r++) tmpf[r] = 0.5 * tmpf[r] * (1 + erf(tmpf[r] * 0.7071067811865476));
        mv(W[P + 'o2_w'], W[P + 'o2_b'], tmpf, tmp);
        for (i = 0; i < H; i++) x[t][i] += tmp[i];
        layerNorm(x[t], W[P + 'ln2_w'], W[P + 'ln2_b'], eps, H);
      }
    }
    var pooled = new Float64Array(H), out = W.cls_b[0];
    for (r = 0; r < H; r++) {
      a = W.pool_b[r]; for (i = 0; i < H; i++) a += W.pool_w[r * H + i] * x[0][i];
      pooled[r] = Math.tanh(a);
    }
    for (r = 0; r < H; r++) out += W.cls_w[r] * pooled[r];
    return out;
  }

  function score(q, sents, maxLen) {
    var m = M, out = [], i, p;
    if (!m) throw new Error('ASKCE.init first');
    for (i = 0; i < sents.length; i++) {
      p = pairIds(m, q, sents[i], maxLen || 128);
      out.push(forward(m, p.ids, p.tt));
    }
    return out;
  }
  return {
    init: init, score: score, ready: function () { return !!M; },
    _pairIds: function (q, s, n) { return pairIds(M, q, s, n || 128); }, _forward: function (ids, tt) { return forward(M, ids, tt); }
  };
})();
if (typeof module !== 'undefined' && module.exports) { module.exports = ASKCE; }
