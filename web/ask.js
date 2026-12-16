var ASKPDF = (function () {
  'use strict';
  var STOP = {};
  var stopList = ('a about above after again all also am an and any are as at be because been before being below ' +
   'between both but by can could did do does doing down during each few for from further had has have having he ' +
   'her here hers him his how i if in into is it its just me more most my no nor not now of off on once only or ' +
   'other our out over own same she should so some such than that the their them then there these they this those ' +
   'through to too under until up very was we were what when where which while who whom why will with would you ' +
   'your tell please explain describe give much many').split(' ');
  (function () { var k; for (k = 0; k < stopList.length; k++) STOP[stopList[k]] = 1; })();

  function fold(t) {
    var out = '', i, c, ch;
    t = String(t);
    for (i = 0; i < t.length; i++) {
      c = t.charCodeAt(i);
      if (c === 0x2018 || c === 0x2019 || c === 0x201a || c === 0x201b) ch = "'";
      else if (c === 0x201c || c === 0x201d) ch = '"';
      else if (c === 0x2013 || c === 0x2014 || c === 0x2212) ch = '-';
      else ch = t.charAt(i);
      out += ch;
    }
    if (out.normalize) out = out.normalize('NFKD');   /* so "cafe" matches "café"; engines without it just drop accents */
    var res = '';
    for (i = 0; i < out.length; i++) if (out.charCodeAt(i) < 128) res += out.charAt(i);
    return res.toLowerCase();
  }
  function endsWith(w, s) { return w.length >= s.length && w.substring(w.length - s.length) === s; }
  function stem(w) {
    var n = w.length;
    if (n > 4 && endsWith(w, 'ies')) w = w.substring(0, n - 3) + 'y';
    else if (n > 5 && endsWith(w, 'ing')) w = w.substring(0, n - 3);
    else if (n > 4 && endsWith(w, 'ed')) w = w.substring(0, n - 2);
    else if (n > 3 && endsWith(w, 's') && !endsWith(w, 'ss')) w = w.substring(0, n - 1);
    n = w.length;
    if (n > 3 && endsWith(w, 'e')) w = w.substring(0, n - 1);
    return w;
  }
  function words(t) {
    var s = fold(t), out = [], i, c, cur = '';
    for (i = 0; i < s.length; i++) {
      c = s.charAt(i);
      if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) cur += c;
      else if (cur) { out.push(cur); cur = ''; }
    }
    if (cur) out.push(cur);
    return out;
  }
  /* words that only frame a question; dropped from the QUERY (never from the index) */
  var SOFT = {};
  ('need needs want get got often long soon quickly usually typically generally exactly really actually ever ' +
   'anyone someone everyone happen happens mean means allowed able possible').split(' ').forEach(function (w) { SOFT[w] = 1; });
  var HOWW = { long: 1, often: 1, soon: 1, quickly: 1, far: 1, old: 1, early: 1, late: 1, fast: 1 };
  function qterms(t) {
    var w = words(t), out = [], i;
    for (i = 0; i < w.length; i++) {
      if (STOP[w[i]]) continue;
      out.push({ w: w[i], s: stem(w[i]), soft: !!(SOFT[w[i]] || (i > 0 && w[i - 1] === 'how' && HOWW[w[i]])) });
    }
    return out;
  }
  function stems(t) {
    var w = words(t), out = [], i;
    for (i = 0; i < w.length; i++) if (!STOP[w[i]]) out.push(stem(w[i]));
    return out;
  }

  var DEF = { topK: 5, nSent: 3, minCover: 0.6, minScore: 0, adjBonus: 0.25, passW: 0.1, headW: 1, firstW: 0.05, minCoverMiss: 0.4, minGain: 0.15, ctxWords: 8, nAlt: 2, useCE: true, ceK: 5, ceFuse: 0.5, ceMin: -1e9, ceMaxLen: 128 };
  // With the fine-tuned model loaded, it decides refusals (tuned on SQuAD v2 incl. unanswerables), so the word-overlap gate is off.
  var CEDEF = { minCover: 0, minCoverMiss: 0, ceMin: -1 };
  function ceOn() { return typeof ASKCE !== 'undefined' && ASKCE.ready && ASKCE.ready(); }
  function opt(o, k) { if (o && o[k] !== undefined) return o[k]; if (CEDEF[k] !== undefined && ceOn() && (!o || o.useCE !== false)) return CEDEF[k]; return DEF[k]; }

  function setOf(list) { var s = {}, i; for (i = 0; i < list.length; i++) s[list[i]] = 1; return s; }
  function coverOf(set, uq, idf, total) {
    var i, c = 0;
    for (i = 0; i < uq.length; i++) if (set[uq[i]]) c += idf[i];
    return c / total;
  }

  function answer(ix, question, o) {
    var q = qterms(question), uq = [], raw = [], seen = {}, i, j, e;
    for (i = 0; i < q.length; i++) {
      if (seen[q[i].s]) continue;
      seen[q[i].s] = 1;
      if (q[i].soft && !ix.t[q[i].s]) continue;          /* framing words ("how often") are ignored unless the document uses them */
      uq.push(q[i].s); raw.push(q[i].w);
    }
    if (!uq.length) return { refused: true, reason: 'empty', answer: '', missing: [] };
    var missing = [];
    for (i = 0; i < uq.length; i++) if (!ix.t[uq[i]]) missing.push(raw[i]);

    var N = ix.N, k1 = ix.k1, b = ix.b, avg = ix.avg, oov = Math.log(1 + (N + 0.5) / 0.5);
    var idf = [], total = 0;
    for (i = 0; i < uq.length; i++) { e = ix.t[uq[i]]; idf.push(e ? e[0] : oov); total += idf[i]; }
    var score = {}, ids = [], pid, tf, tfn;
    for (i = 0; i < uq.length; i++) {
      e = ix.t[uq[i]]; if (!e) continue;
      for (j = 1; j < e.length; j += 2) {
        pid = e[j]; tf = e[j + 1];
        tfn = tf * (k1 + 1) / (tf + k1 * (1 - b + b * ix.dl[pid] / avg));
        if (score[pid] === undefined) { score[pid] = 0; ids.push(pid); }
        score[pid] += e[0] * tfn;
      }
    }
    if (!ids.length) return { refused: true, reason: 'no terms found', answer: '', missing: missing, cover: 0, bm: 0 };
    ids.sort(function (x, y) { return score[y] - score[x]; });
    var K = Math.min(opt(o, 'topK'), ids.length), top = score[ids[0]], cand = [], c, s, P, sentSt, present, hs;
    for (c = 0; c < K; c++) {
      pid = ids[c]; P = ix.P[pid]; sentSt = [];
      present = setOf(stems(P[1]));
      for (s = 0; s < P[2].length; s++) {
        var st = stems(P[2][s]); sentSt.push(st);
        for (j = 0; j < st.length; j++) present[st[j]] = 1;
      }
      /* adjacency: consecutive query terms that are also consecutive in the passage */
      var adj = 0, ap, a1, a2, jj;
      for (s = 0; s < sentSt.length; s++) {
        for (ap = 0; ap + 1 < sentSt[s].length; ap++) {
          a1 = -1; a2 = -1;
          for (jj = 0; jj < uq.length; jj++) { if (uq[jj] === sentSt[s][ap]) a1 = jj; if (uq[jj] === sentSt[s][ap + 1]) a2 = jj; }
          if (a1 >= 0 && a2 === a1 + 1) adj += (idf[a1] + idf[a2]) / (2 * total);
        }
      }
      var cov = coverOf(present, uq, idf, total);
      cand.push({ pid: pid, bm: score[pid], cover: cov, adj: adj, sents: sentSt, head: coverOf(setOf(stems(P[1])), uq, idf, total),
                  rank: score[pid] / top + cov + opt(o, 'adjBonus') * adj });
    }
    cand.sort(function (x, y) { return y.rank - x.rank; });
    var best = cand[0];
    var info = { cover: best.cover, bm: best.bm, page: ix.P[best.pid][0], refused: false, answer: '', missing: missing };
    if (best.cover < (missing.length ? opt(o, 'minCoverMiss') : opt(o, 'minCover')) || best.bm < opt(o, 'minScore')) {
      info.refused = true; info.reason = 'low support';
      return info;
    }
    var bs = null, bsScore = -1, n = Math.min(opt(o, 'nSent'), cand.length), sc, set, pool = [], ranked = null;
    for (c = 0; c < n; c++) {
      for (s = 0; s < cand[c].sents.length; s++) {
        set = setOf(cand[c].sents[s]);
        sc = coverOf(set, uq, idf, total) + opt(o, 'passW') * (cand[c].rank / best.rank) +
             opt(o, 'headW') * cand[c].head + (s === 0 ? opt(o, 'firstW') : 0);
        pool.push({ c: c, s: s, sc: sc });
        if (sc > bsScore) { bsScore = sc; bs = { c: c, s: s }; }
      }
    }
    /* second stage: a small neural cross-encoder reads (question, sentence) for the best few candidates */
    if (opt(o, 'useCE') && typeof ASKCE !== 'undefined' && ASKCE.ready && ASKCE.ready() && pool.length) {
      pool.sort(function (x, y) { return y.sc - x.sc; });
      var K = Math.min(opt(o, 'ceK'), pool.length), texts = [], z1 = 0, z2 = 0, m1, m2, v1 = 0, v2 = 0, ces, fused, fb = -1e30, fi = 0;
      for (g = 0; g < K; g++) texts.push(ix.P[cand[pool[g].c].pid][2][pool[g].s]);
      ces = ASKCE.score(question, texts, opt(o, 'ceMaxLen'));
      for (g = 0; g < K; g++) { z1 += ces[g]; z2 += pool[g].sc; }
      m1 = z1 / K; m2 = z2 / K;
      for (g = 0; g < K; g++) { v1 += (ces[g] - m1) * (ces[g] - m1); v2 += (pool[g].sc - m2) * (pool[g].sc - m2); }
      v1 = Math.sqrt(v1 / K) + 1e-9; v2 = Math.sqrt(v2 / K) + 1e-9;
      var ceMax = -1e30, fz = [];
      for (g = 0; g < K; g++) {
        if (ces[g] > ceMax) ceMax = ces[g];
        fused = (ces[g] - m1) / v1 + opt(o, 'ceFuse') * (pool[g].sc - m2) / v2;
        fz.push({ f: fused, c: pool[g].c, s: pool[g].s });
        if (fused > fb) { fb = fused; fi = g; }
      }
      fz.sort(function (x, y) { return y.f - x.f; }); ranked = fz;
      info.ce = { max: ceMax, scores: ces };
      if (ceMax < opt(o, 'ceMin')) { info.refused = true; info.reason = 'ce'; return info; }
      bs = { c: pool[fi].c, s: pool[fi].s };
    }
    var CP = cand[bs.c], PG = ix.P[CP.pid], txt = PG[2][bs.s], chosen = [bs.s];
    /* a second sentence from the same passage if it covers query terms the first one missed */
    var have = setOf(CP.sents[bs.s]), gain, bestGain = 0, bestS = -1, uncovered = 0, g;
    for (g = 0; g < uq.length; g++) if (!have[uq[g]]) uncovered += idf[g];
    for (s = 0; s < CP.sents.length; s++) {
      if (s === bs.s) continue;
      set = setOf(CP.sents[s]); gain = 0;
      for (g = 0; g < uq.length; g++) if (!have[uq[g]] && set[uq[g]]) gain += idf[g];
      if (gain > bestGain) { bestGain = gain; bestS = s; }
    }
    if (bestS >= 0 && bestGain / total >= opt(o, 'minGain')) chosen.push(bestS);
    chosen.sort(function (x, y) { return x - y; });
    txt = '';
    for (g = 0; g < chosen.length; g++) txt += (g ? ' ' : '') + PG[2][chosen[g]];
    if (chosen.length === 1 && txt.split(' ').length < opt(o, 'ctxWords') && chosen[0] + 1 < PG[2].length) txt += ' ' + PG[2][chosen[0] + 1];
    /* runners-up from the same ranking, shown as other possible answers */
    var alts = [], aq, ap, atx, seenTx = {};
    if (!ranked) { ranked = pool.slice().sort(function (x, y) { return y.sc - x.sc; }); }
    seenTx[txt] = 1;
    for (g = 0; g < ranked.length && alts.length < opt(o, 'nAlt'); g++) {
      aq = ranked[g]; ap = ix.P[cand[aq.c].pid];
      if (aq.c === bs.c && chosen.indexOf(aq.s) >= 0) continue;
      atx = ap[2][aq.s];
      if (seenTx[atx] || txt.indexOf(atx) >= 0 || atx.split(' ').length < 4) continue;
      seenTx[atx] = 1;
      alts.push({ text: atx, page: ap[0], heading: ap[1] });
    }
    var also = [], pgN;
    for (c = 0; c < cand.length && also.length < 2; c++) {
      pgN = ix.P[cand[c].pid][0];
      if (pgN !== PG[0]) { var dup = false; for (j = 0; j < also.length; j++) if (also[j] === pgN) dup = true; if (!dup) also.push(pgN); }
    }
    info.answer = txt; info.page = PG[0]; info.heading = PG[1]; info.also = also; info.alts = alts; info.cover = CP.cover;
    return info;
  }
  return { answer: answer, qterms: qterms, stems: stems, words: words, stem: stem, DEF: DEF };
})();
if (typeof module !== 'undefined' && module.exports) { module.exports = ASKPDF; }
