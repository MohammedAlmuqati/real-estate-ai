// محرك التنبؤ: يشغّل النماذج المدرَّبة داخل المتصفح ويعيد أفضل سعر متوقع
(function (root) {
  const CAT = ["city", "district", "property_type", "property_classification"];

  // x: {city, district, property_type, property_classification} كأرقام فهرسة + space
  function rfTrees(M, x) {
    const r = M.rf.rank;
    const v = CAT.map(c => r[c][x[c]]).concat([x.space]);
    return M.rf.trees.map(([f, thr, L, R, val]) => {
      let n = 0;
      while (f[n] >= 0) n = v[f[n]] <= thr[n] ? L[n] : R[n];
      return val[n];
    });
  }

  function linear(M, x) {
    const lr = M.lr;
    let p = lr.intercept + lr.num[0] * (x.space - lr.mean[0]) / lr.scale[0];
    CAT.forEach(c => { p += lr.cat[c][x[c]]; });
    return p;
  }

  function neural(M, x) {
    const nn = M.nn;
    let a = new Float64Array(nn.catWidth + 1);
    CAT.forEach(c => { const i = nn.inmap[c][x[c]]; if (i >= 0) a[i] = 1; });
    a[nn.catWidth] = (x.space - nn.mean[0]) / nn.scale[0];
    for (let l = 0; l < nn.W.length; l++) {
      const W = nn.W[l], b = nn.b[l], out = Float64Array.from(b);
      for (let i = 0; i < a.length; i++) {
        const ai = a[i];
        if (ai === 0) continue;
        const row = W[i];
        for (let j = 0; j < out.length; j++) out[j] += ai * row[j];
      }
      if (l < nn.W.length - 1) for (let j = 0; j < out.length; j++) out[j] = Math.max(0, out[j]);
      a = out;
    }
    return a[0] * nn.yscale + nn.ymean;
  }

  // أفضل تقدير = متوسط الغابة العشوائية والشبكة العصبية (الأدق على بيانات الاختبار)
  function predict(M, x) {
    const trees = rfTrees(M, x);
    const rf = trees.reduce((s, t) => s + t, 0) / trees.length;
    const nn = Math.max(0, neural(M, x));
    return { best: (rf + nn) / 2, rf, nn, lr: Math.max(0, linear(M, x)) };
  }

  const api = { predict, rfTrees, linear, neural };
  if (typeof module !== "undefined") module.exports = api; else root.Predictor = api;
})(typeof window !== "undefined" ? window : globalThis);
