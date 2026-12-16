var ASKPDF_DOC = (typeof ASKPDF_DOC === 'undefined') ? this : ASKPDF_DOC;
var ASKPDF_IX = (typeof ASKPDF_IX === 'undefined') ? null : ASKPDF_IX;
var ASKPDF_CE_TRIED = (typeof ASKPDF_CE_TRIED === 'undefined') ? false : ASKPDF_CE_TRIED;
var ASKPDF_LASTQ = (typeof ASKPDF_LASTQ === 'undefined') ? null : ASKPDF_LASTQ;
function aqf(n) { return ASKPDF_DOC.getField('askpdf_' + n); }
function aqstatus(m) { try { aqf('status').value = String(m); } catch (e) {} }
function aqnow() { return new Date().getTime(); }
function aqcols() {
  try { var r = aqf('answer').rect; return Math.max(40, Math.floor((r[2] - r[0] - 8) / 5.3)); } catch (e) { return 80; }
}
function aqwrap(t, w) {
  var parts = String(t).split(String.fromCharCode(10)), out = [], p, words, lines, cur, i;
  for (p = 0; p < parts.length; p++) {
    words = parts[p].split(' '); lines = []; cur = '';
    for (i = 0; i < words.length; i++) {
      if (cur.length && cur.length + 1 + words[i].length > w) { lines.push(cur); cur = words[i]; }
      else cur = cur.length ? cur + ' ' + words[i] : words[i];
    }
    lines.push(cur); out.push(lines.join(String.fromCharCode(10)));
  }
  return out.join(String.fromCharCode(10));
}
function aqindex() {
  if (!ASKPDF_IX) {
    var s = String(aqf('w').value);
    ASKPDF_IX = (typeof JSON !== 'undefined' && JSON.parse) ? JSON.parse(s) : eval('(' + s + ')');
  }
  if (!ASKPDF_CE_TRIED) {
    ASKPDF_CE_TRIED = true;
    try {
      var m = aqf('m'), mv = m ? String(m.value) : '';
      if (mv.length > 1000 && typeof ASKCE !== 'undefined') ASKCE.init(mv);
    } catch (e) { aqstatus('model not loaded (' + e + '); using plain search'); }
  }
  return ASKPDF_IX;
}
function aqrun(q) {
  var t0 = aqnow(), nl = String.fromCharCode(10), r, out;
  ASKPDF_LASTQ = q;
  try {
    r = ASKPDF.answer(aqindex(), q);
    if (r.refused) {
      out = "I can't find that in this document.";
      if (r.missing && r.missing.length) out += nl + nl + 'It never uses: ' + r.missing.join(', ') + '. Try different words.';
      else if (r.reason === 'empty') out = 'Type a question about the document.';
    } else {
      out = r.answer + nl + nl + '(PDF page ' + r.page + (r.heading && r.heading.length <= 60 && !/[(=)]/.test(r.heading) ? ', ' + r.heading : '') + ')';
      if (r.missing && r.missing.length)
        out = 'Closest match. Your question uses "' + r.missing.join('", "') + '", which this document never mentions, so this may not answer it.' + nl + nl + out;
      if (r.alts && r.alts.length) {
        out += nl + nl + 'Other possible answers:';
        for (var ai = 0; ai < r.alts.length; ai++) {
          var at = r.alts[ai].text;
          if (at.length > 190) at = at.slice(0, 187) + '...';
          out += nl + '- ' + at + ' (PDF page ' + r.alts[ai].page + ')';
        }
      } else if (r.also && r.also.length) out += nl + 'Also see page ' + r.also.join(', ') + '.';
    }
    aqf('answer').value = aqwrap(out, aqcols());
    aqstatus('answered in ' + (aqnow() - t0) + ' ms. Edit the question and press Enter to ask another.');
  } catch (e) { aqstatus('error: ' + e); }
}
function aqgo() {
  try {
    var st = aqf('state'), now = aqnow(), seen = st ? Number(st.value) : 0;
    if (!seen) { if (st) st.value = String(now); aqstatus('Ready. Type a question and press Enter.'); return; }
    if (now - seen < 1500) return;
    var q = String(aqf('question').value || '');
    if (q === ASKPDF_LASTQ) return;
    aqrun(q);
  } catch (e) { aqstatus('error: ' + e); }
}
aqgo();
