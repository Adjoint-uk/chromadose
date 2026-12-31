/* chromadose web — first-pass UI.
 *
 * A dependency-free single-page app over the FastAPI backend (/api/*). State
 * lives in memory only: nothing is written to localStorage or cookies, because
 * exports can carry identifiers. The UI asks for anonymised case IDs only.
 */
(function () {
  "use strict";

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  var STEPS = ["calibrate", "solve", "compare", "export", "batch", "plan"];

  var state = {
    calFiles: [],       // [{ file, dose }]
    calibration: null,  // parsed calibration JSON from the backend
    filmFile: null,
    measured: null,     // { blob, label }
    reference: null,    // File: .npy on the measured dose's grid
    refDose: null,      // File: DICOM RT Dose the reference is made from
    refMadeFor: null,   // { measured, pixel } the reference was made for
    lastMethod: "",
    gammaDone: false,
    planFile: null,
    batch: [],          // [{ file, status, result, notes }] for the batch tool
    batchRunning: false,
    batchStop: false,
    exportPlan: null,   // File: RT Plan whose beam is recorded in the exports
    calLateral: null,   // File: lateral correction JSON for calibration films
    solveLateral: null, // File: lateral correction JSON for the treatment film
    methodInfo: {},     // name -> { label, description, validated }
    maxUploadBytes: 0   // per-request cap reported by the server; 0 = unknown
  };

  var FALLBACK_METHODS = [
    { name: "micke", label: "Micke (multichannel)", description: "", validated: true },
    { name: "mayer", label: "Mayer (multichannel)", description: "", validated: true }
  ];

  /* ---------- helpers ---------- */

  function fmt(n, digits) {
    if (n === null || n === undefined || !isFinite(n)) { return "–"; }
    return Number(n).toFixed(digits === undefined ? 3 : digits).replace(/^-(0(\.0*)?)$/, "$1");
  }

  function b64ToBlob(b64, type) {
    var bin = atob(b64);
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) { bytes[i] = bin.charCodeAt(i); }
    return new Blob([bytes], { type: type || "application/octet-stream" });
  }

  function download(blob, filename) {
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  function errorText(body, fallback) {
    var d = body && body.detail;
    if (typeof d === "string") { return d; }
    if (Array.isArray(d)) {
      return d.map(function (e) { return e.msg || JSON.stringify(e); }).join("; ");
    }
    return fallback;
  }

  // POST multipart form data; resolves JSON or a Blob. Rejects with a readable Error.
  function api(path, form, wantBlob) {
    var total = 0;
    form.forEach(function (v) { if (v && typeof v.size === "number") { total += v.size; } });
    if (state.maxUploadBytes && total > state.maxUploadBytes) {
      return Promise.reject(new Error(
        "These files total " + (total / 1e6).toFixed(1) + " MB, over the server's limit of " +
        (state.maxUploadBytes / 1e6).toFixed(0) + " MB per request. Crop the scans or lower the scan resolution."));
    }
    return fetch(path, { method: "POST", body: form }).then(function (res) {
      if (res.ok) { return wantBlob ? res.blob() : res.json(); }
      return res.json().catch(function () { return null; }).then(function (body) {
        throw new Error(errorText(body, "Request failed (" + res.status + " " + res.statusText + ")"));
      });
    }, function () {
      throw new Error("Could not reach the server. Is the backend running?");
    });
  }

  function message(id, kind, text) {
    var el = $("#msg-" + id);
    el.className = "msg" + (text ? " " + kind : "");
    el.textContent = text || "";
  }

  // Run `work` with the button disabled and aria-busy (CSS shows a spinner).
  function busy(btn, work) {
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    function done() {
      btn.removeAttribute("aria-busy");
      refresh();
    }
    return Promise.resolve().then(work).then(
      function (v) { done(); return v; },
      function (e) { done(); throw e; }
    );
  }

  function stat(key, value, unit) {
    var d = document.createElement("div");
    d.className = "stat";
    var k = document.createElement("span");
    k.className = "k";
    k.textContent = key;
    var v = document.createElement("span");
    v.className = "v";
    v.textContent = value;
    d.appendChild(k);
    d.appendChild(v);
    if (unit) {
      var u = document.createElement("span");
      u.className = "u";
      u.textContent = unit;
      d.appendChild(u);
    }
    return d;
  }

  function dropzone(root, onFiles) {
    var input = $("input", root);
    function take(list) {
      var files = Array.prototype.slice.call(list || []);
      if (files.length) { onFiles(files); }
    }
    input.addEventListener("change", function () { take(input.files); input.value = ""; });
    ["dragenter", "dragover"].forEach(function (t) {
      root.addEventListener(t, function (e) { e.preventDefault(); root.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (t) {
      root.addEventListener(t, function (e) { e.preventDefault(); root.classList.remove("over"); });
    });
    root.addEventListener("drop", function (e) { take(e.dataTransfer && e.dataTransfer.files); });
  }

  function fileLine(id, text) {
    var el = $(id);
    el.textContent = "";
    if (!text) { el.hidden = true; return; }
    var s = document.createElement("strong");
    s.textContent = text;
    el.appendChild(s);
    el.hidden = false;
  }

  /* ---------- navigation ---------- */

  // Render a step. The URL hash is the source of truth, so Back/Forward, deep
  // links and hand-edited URLs all work; an unknown hash falls back to step 1.
  function showStep(name) {
    if (STEPS.indexOf(name) < 0) { name = "calibrate"; }
    STEPS.forEach(function (s) { $("#step-" + s).hidden = s !== name; });
    $$(".steps button").forEach(function (b) {
      if (b.dataset.step === name) { b.setAttribute("aria-current", "step"); }
      else { b.removeAttribute("aria-current"); }
    });
    if (location.hash !== "#" + name) { history.replaceState(null, "", "#" + name); }
    refresh();
  }

  // User-initiated navigation. Setting the hash adds a history entry (so Back
  // works) and fires "hashchange" a tick later; we render now rather than wait,
  // and that later render of the same step is a harmless repeat.
  function navigate(name) {
    if (location.hash.slice(1) !== name) { location.hash = name; }
    showStep(name);
    window.scrollTo(0, 0);
    $("#main").focus();
  }

  function markDone(step, isDone) {
    var b = $('.steps button[data-step="' + step + '"]');
    b.parentElement.classList.toggle("done", !!isDone);
  }

  // Re-evaluate every enabled/visible condition from current state.
  function refresh() {
    // A reference made from DICOM fits one measured dose and pixel size only.
    var made = state.refMadeFor;
    if (made && (made.measured !== state.measured || made.pixel !== numberAt("pixel"))) { dropMadeReference(); }
    $("#btn-reference").disabled = !(state.measured && state.refDose) || $("#btn-reference").hasAttribute("aria-busy");
    $("#btn-calibrate").disabled = state.calFiles.length < 2 || $("#btn-calibrate").hasAttribute("aria-busy");
    $("#solve-needs-cal").hidden = !!state.calibration;
    $("#btn-solve").disabled = !(state.calibration && state.filmFile) || $("#btn-solve").hasAttribute("aria-busy");
    $("#btn-gamma").disabled = !(state.measured && state.reference) || $("#btn-gamma").hasAttribute("aria-busy");
    $("#btn-plan").disabled = !state.planFile || $("#btn-plan").hasAttribute("aria-busy");
    $$("[data-export]").forEach(function (b) {
      b.disabled = !state.measured || b.hasAttribute("aria-busy");
    });

    $$("[data-measured-line]").forEach(function (el) {
      el.textContent = "";
      if (state.measured) {
        var s = document.createElement("strong");
        s.textContent = state.measured.label;
        el.appendChild(s);
      } else {
        el.textContent = el.dataset.empty || el.textContent;
      }
    });
    $("#export-ref-line").textContent = state.reference
      ? "Reference: " + state.reference.name + ". Gamma will be included."
      : "No reference. The report and SR will omit the gamma section. Add one in step 3.";

    refreshBatch();

    markDone("calibrate", !!state.calibration);
    markDone("solve", !!state.measured);
    markDone("compare", state.gammaDone);
  }

  /* ---------- backend status ---------- */

  function loadHealth() {
    var box = $("#status");
    var text = $("#status-text");
    fetch("/api/health").then(function (r) { return r.json(); }).then(function (h) {
      box.className = "status ok";
      text.textContent = "Server ready";
      var ver = document.createElement("span");
      ver.className = "ver";
      ver.textContent = " · chromadose " + h.chromadose_version;
      text.appendChild(ver);
      var info = h.method_info || (h.methods || ["micke"]).map(function (m) {
        return { name: m, label: m.charAt(0).toUpperCase() + m.slice(1), description: "", validated: true };
      });
      fillMethods(info);
      if (h.max_upload_mb) {
        state.maxUploadBytes = h.max_upload_mb * 1e6;
        $("#upload-limit").textContent = "Uploads are limited to " + Math.round(h.max_upload_mb) + " MB per request.";
      }
    }).catch(function () {
      box.className = "status down";
      text.textContent = "Server unreachable";
      if (!$("#method").options.length) { fillMethods(FALLBACK_METHODS); }
    });
  }

  function fillMethods(list) {
    var sel = $("#method");
    var current = sel.value;
    sel.textContent = "";
    state.methodInfo = {};
    list.forEach(function (m) {
      state.methodInfo[m.name] = m;
      var o = document.createElement("option");
      o.value = m.name;
      o.textContent = m.label || m.name;
      sel.appendChild(o);
    });
    if (current && state.methodInfo[current]) { sel.value = current; }
    updateMethodUI();
  }

  function updateMethodUI() {
    var m = state.methodInfo[$("#method").value] || {};
    var experimental = m.validated === false;
    // The experimental callout says it all; don't repeat the caveat above it.
    $("#method-desc").textContent = experimental ? "" : (m.description || "");
    $("#method-experimental").hidden = !experimental;
    $("#smoothing-field").hidden = m.name !== "smoothed";
  }

  // Optional lateral-correction JSON picker: input, name label, remove button.
  function lateralPicker(prefix, key) {
    var input = $("#" + prefix + "-lateral");
    var name = $("#" + prefix + "-lateral-name");
    var clear = $("#" + prefix + "-lateral-clear");
    function set(file) {
      state[key] = file;
      name.textContent = file ? file.name : "None";
      clear.hidden = !file;
    }
    input.addEventListener("change", function () {
      var f = input.files[0];
      input.value = "";
      if (!f) { return; }
      f.text().then(function (txt) {
        var data = JSON.parse(txt);
        if (!data.format || !data.channels) { throw new Error("not lateral"); }
        set(f);
      }).catch(function () {
        set(null);
        message(prefix === "cal" ? "calibrate" : "solve", "error",
          "That file is not a chromadose lateral correction (make one with chromadose lateral-fit).");
      });
    });
    clear.addEventListener("click", function () { set(null); });
  }

  /* ---------- 1 · calibrate ---------- */

  function guessDose(name) {
    var m = /(\d+(?:\.\d+)?)\s*gy/i.exec(name);
    return m ? m[1] : "";
  }

  function renderCalTable() {
    var body = $("#cal-table tbody");
    body.textContent = "";
    state.calFiles.forEach(function (row, i) {
      var tr = document.createElement("tr");

      var tdName = document.createElement("td");
      tdName.textContent = row.file.name;

      var tdDose = document.createElement("td");
      var input = document.createElement("input");
      input.type = "number";
      input.step = "any";
      input.min = "0";
      input.value = row.dose;
      input.setAttribute("aria-label", "Dose in Gy for " + row.file.name);
      input.addEventListener("input", function () { row.dose = input.value; });
      tdDose.appendChild(input);

      var tdRm = document.createElement("td");
      var rm = document.createElement("button");
      rm.type = "button";
      rm.className = "rm";
      rm.textContent = "✕";
      rm.setAttribute("aria-label", "Remove " + row.file.name);
      rm.addEventListener("click", function () {
        state.calFiles.splice(i, 1);
        renderCalTable();
        refresh();
      });
      tdRm.appendChild(rm);

      tr.appendChild(tdName);
      tr.appendChild(tdDose);
      tr.appendChild(tdRm);
      body.appendChild(tr);
    });
    $("#cal-table-wrap").hidden = state.calFiles.length === 0;
  }

  function calibrationChart(cal) {
    var W = 480, H = 270, m = { l: 48, r: 14, t: 12, b: 38 };
    var doses = cal.doses || [];
    var maxD = (Math.max.apply(null, doses) || 1) * 1.1;
    var channels = [["red", "#d9534f", 0], ["green", "#2f9e57", 1], ["blue", "#3b7ddd", 2]];

    function curve(p, d) { return (p.r + p.s * d) / (p.t + d); }

    var ys = [];
    channels.forEach(function (c) {
      var p = cal.fit_params[c[0]];
      for (var i = 0; i <= 60; i++) { ys.push(curve(p, maxD * i / 60)); }
      (cal.pixel_values || []).forEach(function (row) { ys.push(row[c[2]]); });
    });
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var pad = (y1 - y0) * 0.08 || 0.05;
    y0 -= pad; y1 += pad;

    function X(d) { return m.l + (d / maxD) * (W - m.l - m.r); }
    function Y(v) { return H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b); }

    var svg = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Calibration curves: pixel value against dose for the red, green and blue channels">';
    for (var t = 0; t <= 4; t++) {
      var gy = y0 + (y1 - y0) * t / 4, gx = maxD * t / 4;
      svg += '<line class="grid" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + Y(gy) + '" y2="' + Y(gy) + '"/>';
      svg += '<text x="' + (m.l - 6) + '" y="' + (Y(gy) + 4) + '" text-anchor="end">' + gy.toFixed(2) + "</text>";
      svg += '<text x="' + X(gx) + '" y="' + (H - m.b + 16) + '" text-anchor="middle">' + gx.toFixed(1) + "</text>";
    }
    svg += '<text x="' + (W / 2) + '" y="' + (H - 4) + '" text-anchor="middle">Dose (Gy)</text>';
    svg += '<text transform="translate(12 ' + (H / 2) + ') rotate(-90)" text-anchor="middle">Pixel value</text>';

    channels.forEach(function (c) {
      var p = cal.fit_params[c[0]];
      var path = "";
      for (var i = 0; i <= 80; i++) {
        var d = maxD * i / 80;
        path += (i ? "L" : "M") + X(d).toFixed(1) + " " + Y(curve(p, d)).toFixed(1);
      }
      svg += '<path d="' + path + '" fill="none" stroke="' + c[1] + '" stroke-width="2"/>';
      (cal.pixel_values || []).forEach(function (row, i) {
        svg += '<circle cx="' + X(doses[i]).toFixed(1) + '" cy="' + Y(row[c[2]]).toFixed(1) + '" r="3.5" fill="' + c[1] + '"/>';
      });
    });
    return svg + "</svg>";
  }

  // A bad fit can give coefficients in the millions, which would push the table off the page.
  function coef(v) { return Math.abs(v) >= 1e4 ? v.toExponential(3) : fmt(v, 4); }

  function showCalibration(cal, note) {
    // The backend's warnings are about these films, not part of the calibration file.
    var warnings = Array.isArray(cal.warnings) ? cal.warnings : [];
    delete cal.warnings;
    state.calibration = cal;
    var notes = $("#cal-notes");
    notes.textContent = "";
    warnings.forEach(function (w) {
      var li = document.createElement("li");
      li.textContent = w;
      notes.appendChild(li);
    });
    notes.hidden = !warnings.length;
    var body = $("#cal-fit tbody");
    body.textContent = "";
    ["red", "green", "blue"].forEach(function (ch) {
      var p = cal.fit_params[ch];
      var tr = document.createElement("tr");
      [ch.charAt(0).toUpperCase() + ch.slice(1), coef(p.r), coef(p.s), coef(p.t)].forEach(function (v) {
        var td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    $("#cal-chart").innerHTML = calibrationChart(cal);
    $("#cal-result").hidden = false;
    message("calibrate", "ok", note);
    refresh();
  }

  function initCalibrate() {
    dropzone($("#cal-drop"), function (files) {
      files.forEach(function (f) { state.calFiles.push({ file: f, dose: guessDose(f.name) }); });
      // Order by dose (unknown last) so the table reads low → high. Done once on
      // add, not on edit, so rows don't jump while the user is typing.
      state.calFiles.sort(function (a, b) {
        var x = a.dose === "" ? Infinity : Number(a.dose);
        var y = b.dose === "" ? Infinity : Number(b.dose);
        return x - y || (a.file.name < b.file.name ? -1 : 1);
      });
      renderCalTable();
      refresh();
    });

    $("#btn-calibrate").addEventListener("click", function () {
      var btn = this;
      var doses = state.calFiles.map(function (r) { return r.dose; });
      if (doses.some(function (d) { return d === "" || isNaN(Number(d)); })) {
        message("calibrate", "error", "Enter a dose in Gy for every film.");
        return;
      }
      var form = new FormData();
      form.append("doses", doses.join(","));
      state.calFiles.forEach(function (r) { form.append("films", r.file, r.file.name); });
      if (state.calLateral) { form.append("lateral", state.calLateral, state.calLateral.name); }
      message("calibrate", "info", "Fitting response curves…");
      busy(btn, function () { return api("/api/calibrate", form); }).then(function (cal) {
        showCalibration(cal, "Calibration built from " + state.calFiles.length + " films" +
          (state.calLateral ? ", with lateral correction." : "."));
      }).catch(function (e) { message("calibrate", "error", e.message); });
    });

    lateralPicker("cal", "calLateral");

    $("#cal-json").addEventListener("change", function () {
      var f = this.files[0];
      this.value = "";
      if (!f) { return; }
      f.text().then(function (txt) {
        var cal = JSON.parse(txt);
        if (!cal.fit_params || !cal.fit_params.red || !cal.fit_params.green || !cal.fit_params.blue) {
          throw new Error("missing fit_params");
        }
        $("#cal-json-name").textContent = f.name;
        showCalibration(cal, "Loaded calibration from " + f.name + ".");
      }).catch(function () {
        message("calibrate", "error", "That file is not a chromadose calibration JSON.");
      });
    });

    $("#btn-cal-download").addEventListener("click", function () {
      download(new Blob([JSON.stringify(state.calibration, null, 2)], { type: "application/json" }), "calibration.json");
    });
  }

  /* ---------- 2 · solve ---------- */

  // The step 2 settings, read once so that a batch is not changed half way.
  function solveSettings() {
    return {
      calibration: new Blob([JSON.stringify(state.calibration)], { type: "application/json" }),
      method: $("#method").value,
      smoothing: $("#smoothing-mm").value || "1.0",
      lateral: state.solveLateral,
      lateralOrigin: $("#lateral-origin").value,
      lateralAxis: $("#lateral-axis").value
    };
  }

  function solveForm(film, s) {
    var form = new FormData();
    form.append("film", film, film.name);
    form.append("calibration", s.calibration, "calibration.json");
    form.append("method", s.method);
    if (s.method === "smoothed") { form.append("smoothing_mm", s.smoothing); }
    if (s.lateral) {
      form.append("lateral", s.lateral, s.lateral.name);
      if (s.lateralOrigin !== "") { form.append("lateral_origin_mm", s.lateralOrigin); }
      form.append("lateral_axis", s.lateralAxis);
    }
    return form;
  }

  function initSolve() {
    $("#method").addEventListener("change", updateMethodUI);
    lateralPicker("solve", "solveLateral");

    dropzone($("#film-drop"), function (files) {
      state.filmFile = files[0];
      fileLine("#film-name", state.filmFile.name);
      refresh();
    });

    $("#btn-solve").addEventListener("click", function () {
      var btn = this;
      var settings = solveSettings();
      var method = settings.method;
      var form = solveForm(state.filmFile, settings);
      message("solve", "info", "Calculating dose…");
      busy(btn, function () { return api("/api/solve", form); }).then(function (res) {
        var stats = $("#solve-stats");
        stats.textContent = "";
        stats.appendChild(stat("Maximum", fmt(res.max_dose_gy), "Gy"));
        stats.appendChild(stat("Mean", fmt(res.mean_dose_gy), "Gy"));
        stats.appendChild(stat("Mean uncertainty", fmt(res.mean_uncertainty_gy), "Gy"));
        stats.appendChild(stat("Size", res.shape[1] + " × " + res.shape[0], "px"));
        var notes = $("#solve-notes");
        notes.textContent = "";
        (res.warnings || []).forEach(function (w) {
          var li = document.createElement("li");
          li.textContent = w;
          notes.appendChild(li);
        });
        notes.hidden = !notes.children.length;
        $("#solve-img").src = res.preview_png;
        $("#solve-result").hidden = false;
        applyFilmScale(res);
        state.lastMethod = method;
        $("#x-method").value = method;
        state.measured = {
          blob: b64ToBlob(res.dose_npy_b64),
          label: "Dose map from " + state.filmFile.name + " (" + method +
            (res.lateral_corrected ? ", lateral corrected" : "") + ")"
        };
        refresh();
        message("solve", "ok", "Dose map ready.");
      }).catch(function (e) { message("solve", "error", e.message); });
    });

    $("#btn-dose-download").addEventListener("click", function () {
      if (state.measured) { download(state.measured.blob, "dose.npy"); }
    });
  }

  /* ---------- 3 · compare ---------- */

  // Forget a reference made from DICOM; a .npy the user chose is left alone.
  function dropMadeReference() {
    if (state.refMadeFor) { state.reference = null; }
    state.refMadeFor = null;
    $("#ref-result").hidden = true;
    if (state.refDose) { fileLine("#ref-name", state.refDose.name); }
  }

  // The step 3 settings for making a reference from a DICOM RT Dose.
  function planeSettings() {
    var s = { dose: state.refDose, plane: $("#ref-plane").value, position: $("#ref-position").value, align: $("#ref-align").value };
    if (s.plane && s.position === "") { throw new Error("Enter the position of the plane in mm."); }
    return s;
  }

  function referenceForm(measured, pixel, s) {
    var form = new FormData();
    form.append("measured", measured, "measured.npy");
    form.append("dose", s.dose, "dose.dcm");
    form.append("pixel_size_mm", pixel);
    if (s.plane) {
      form.append("plane", s.plane);
      form.append("position_mm", s.position);
    }
    if (s.align !== "") { form.append("align_mm", s.align); }
    return form;
  }

  function gammaForm(measured, reference, pixel, criteria, threshold) {
    var form = new FormData();
    form.append("measured", measured, "measured.npy");
    form.append("reference", reference, "reference.npy");
    form.append("criteria", criteria);
    form.append("threshold", threshold);
    form.append("pixel_size_mm", pixel);
    return form;
  }

  function criteriaText() { return numberAt("dose-crit") + "/" + numberAt("dta-crit"); }

  function initCompare() {
    dropzone($("#ref-drop"), function (files) {
      var isNpy = /\.npy$/i.test(files[0].name);
      dropMadeReference();
      state.reference = isNpy ? files[0] : null;
      state.refDose = isNpy ? null : files[0];
      $("#ref-dicom").hidden = isNpy;
      message("reference", "", "");
      fileLine("#ref-name", files[0].name);
      refresh();
    });

    $("#ref-plane").addEventListener("change", function () {
      $("#ref-position-field").hidden = !this.value;
      dropMadeReference();
      refresh();
    });
    ["#ref-position", "#ref-align"].forEach(function (id) {
      $(id).addEventListener("input", function () { dropMadeReference(); refresh(); });
    });

    $("#btn-reference").addEventListener("click", function () {
      var settings;
      try { settings = planeSettings(); } catch (e) { message("reference", "error", e.message); return; }
      var made = { measured: state.measured, pixel: numberAt("pixel") };
      var form = referenceForm(state.measured.blob, made.pixel, settings);
      var name = state.refDose.name;
      dropMadeReference();
      message("reference", "info", "Reading the dose…");
      busy(this, function () {
        return api("/api/reference", form).then(function (res) {
          message("reference", "", "");
          state.reference = new File([b64ToBlob(res.reference_npy_b64)], "reference.npy");
          state.refMadeFor = made;
          fileLine("#ref-name", name + " · " + res.source);
          var stats = $("#ref-stats");
          stats.textContent = "";
          stats.appendChild(stat("Max dose", fmt(res.max_dose_gy, 2), "Gy"));
          if (res.shift) {
            stats.appendChild(stat("Moved x", fmt(res.shift.dx_mm, 1), "mm"));
            stats.appendChild(stat("Moved y", fmt(res.shift.dy_mm, 1), "mm"));
            stats.appendChild(stat("Turned", fmt(res.shift.angle_deg, 1), "°"));
          }
          var notes = $("#ref-notes");
          notes.textContent = "";
          res.warnings.forEach(function (w) {
            var li = document.createElement("li");
            li.textContent = w;
            notes.appendChild(li);
          });
          notes.hidden = !res.warnings.length;
          $("#ref-img").src = res.preview_png;
          $("#ref-result").hidden = false;
        });
      }).catch(function (e) { message("reference", "error", e.message); });
    });

    $$("[data-measured-input]").forEach(function (input) {
      input.addEventListener("change", function () {
        var f = input.files[0];
        input.value = "";
        if (!f) { return; }
        state.measured = { blob: f, label: "Uploaded " + f.name };
        $("#solve-result").hidden = true;
        refresh();
      });
    });

    $("#btn-gamma").addEventListener("click", function () {
      var btn = this;
      var form = gammaForm(state.measured.blob, state.reference, numberAt("pixel"), criteriaText(), numberAt("threshold"));
      message("compare", "info", "Running gamma analysis…");
      busy(btn, function () { return api("/api/gamma", form); }).then(function (res) {
        var target = Number($("#target-pass").value);
        var box = $("#gamma-pass");
        // No evaluated point is no result, not a 0 % pass rate.
        var none = !res.points_evaluated;
        box.className = "passrate " + (none ? "" : res.pass_rate_pct >= target ? "pass" : res.pass_rate_pct >= target - 5 ? "near" : "fail");
        $("#gamma-pct").textContent = none ? "–" : fmt(res.pass_rate_pct, 1) + "%";
        $("#gamma-meta").textContent = "pass rate · " + res.criteria;
        var stats = $("#gamma-stats");
        stats.textContent = "";
        stats.appendChild(stat("Points evaluated", String(res.points_evaluated)));
        stats.appendChild(stat("Points passed", String(res.points_passed)));
        var notes = $("#gamma-notes");
        notes.textContent = "";
        (res.warnings || []).forEach(function (w) {
          var li = document.createElement("li");
          li.textContent = w;
          notes.appendChild(li);
        });
        notes.hidden = !notes.children.length;
        $("#gamma-img").src = res.preview_png;
        $("#gamma-result").hidden = false;
        state.gammaDone = true;
        refresh();
        if (none) { message("compare", "error", "No point was evaluated, so there is no pass rate."); }
        else { message("compare", "ok", "Gamma analysis complete."); }
      }).catch(function (e) { message("compare", "error", e.message); });
    });
  }

  function numberAt(name) {
    return $('input[data-sync="' + name + '"]').value;
  }

  // Fill the pixel size from the film's own TIFF resolution. If the TIFF had none,
  // the value is a guess, so say so rather than let it pass as a measurement.
  function applyFilmScale(res) {
    if (typeof res.pixel_size_mm !== "number") { return; }
    $$('input[data-sync="pixel"]').forEach(function (o) { o.value = res.pixel_size_mm.toFixed(3); });
    var text = res.dpi_assumed
      ? "Pixel size " + res.pixel_size_mm.toFixed(3) + " mm is a guess: the scan has no resolution in its TIFF. Enter the real value (25.4 ÷ scan DPI) before comparing or exporting."
      : "Pixel size " + res.pixel_size_mm.toFixed(3) + " mm, read from the film scan.";
    $$(".pixel-note").forEach(function (n) {
      n.textContent = text;
      n.classList.toggle("warn", !!res.dpi_assumed);
    });
  }

  // Criteria and pixel size appear in both Compare and Export; keep them equal.
  function initSync() {
    $$("input[data-sync]").forEach(function (input) {
      input.addEventListener("input", function () {
        $$('input[data-sync="' + input.dataset.sync + '"]').forEach(function (o) {
          if (o !== input) { o.value = input.value; }
        });
        refresh();  // a reference made for another pixel size no longer fits
      });
    });
  }

  /* ---------- 4 · export ---------- */

  function exportForm(kind) {
    var form = new FormData();
    // One anonymised case ID fills both DICOM patient name and ID: some systems
    // refuse an RT Dose with an empty name, and there is no reason to ask twice.
    var caseId = $("#x-case-id").value.trim(), plan = $("#x-plan").value;
    var name = caseId, pid = caseId;
    var measured = state.measured.blob;

    if (kind === "rtdose") {
      form.append("dose", measured, "dose.npy");
      form.append("pixel_size_mm", numberAt("pixel"));
      form.append("patient_name", name);
      form.append("patient_id", pid);
      form.append("plan_label", plan);
      appendBeam(form, kind);
    } else if (kind === "sr") {
      form.append("measured", measured, "measured.npy");
      if (state.reference) { form.append("reference", state.reference, state.reference.name); }
      form.append("criteria", numberAt("dose-crit") + "/" + numberAt("dta-crit"));
      form.append("threshold", numberAt("threshold"));
      form.append("pixel_size_mm", numberAt("pixel"));
      form.append("method", $("#x-method").value);
      form.append("film_type", $("#x-film").value);
      form.append("patient_name", name);
      form.append("patient_id", pid);
      form.append("plan_label", plan);
      appendBeam(form, kind);
    } else {
      form.append("measured", measured, "measured.npy");
      if (state.reference) { form.append("reference", state.reference, state.reference.name); }
      form.append("title", $("#x-title").value);
      form.append("patient_id", pid);
      form.append("plan_name", plan);
      form.append("criteria", numberAt("dose-crit") + "/" + numberAt("dta-crit"));
      form.append("threshold", numberAt("threshold"));
      form.append("pixel_size_mm", numberAt("pixel"));
    }
    return form;
  }

  // The beam only goes into the DICOM exports; the PDF has no place for it.
  function appendBeam(form, kind) {
    if (!state.exportPlan) { return; }
    var beam = $("#x-beam").value;
    // The report only has a place for one beam's angles, not for a plan.
    if (kind === "sr" && !beam) { return; }
    form.append("plan", state.exportPlan, "plan.dcm");
    form.append("beam", beam);
  }

  function setExportPlan(file, beams) {
    state.exportPlan = file;
    $("#x-rtplan-name").textContent = file ? file.name : "None";
    $("#x-rtplan-clear").hidden = !file;
    $("#x-beam-row").hidden = !file;
    var sel = $("#x-beam");
    sel.textContent = "";
    var whole = document.createElement("option");
    whole.value = "";
    whole.textContent = "The whole plan";
    sel.appendChild(whole);
    (beams || []).forEach(function (b) {
      var o = document.createElement("option");
      // Numbers are unique within a plan; names need not be.
      o.value = b.beam_number === null ? b.beam_name : String(b.beam_number);
      o.textContent = (b.beam_name || "Beam " + b.beam_number) + " · gantry " + fmt(b.gantry_angle, 1) +
        "°, collimator " + fmt(b.collimator_angle, 1) + "°, couch " + fmt(b.couch_angle, 1) + "°";
      sel.appendChild(o);
    });
  }

  function initExportPlan() {
    var input = $("#x-rtplan");
    var latest = 0;  // ignore the answer for a plan that has since been replaced or removed
    input.addEventListener("change", function () {
      var f = input.files[0];
      input.value = "";
      if (!f) { return; }
      var mine = ++latest;
      setExportPlan(null);
      var form = new FormData();
      form.append("rtplan", f, "plan.dcm");
      message("export", "info", "Reading plan…");
      api("/api/plan-geometry", form).then(function (res) {
        if (mine !== latest) { return; }
        if (!res.beams.length) { throw new Error("That RT Plan has no treatment beams."); }
        setExportPlan(f, res.beams);
        message("export", "", "");
      }).catch(function (e) {
        if (mine === latest) { message("export", "error", e.message); }
      });
    });
    $("#x-rtplan-clear").addEventListener("click", function () {
      latest++;
      setExportPlan(null);
    });
  }

  var EXPORTS = {
    rtdose: { path: "/api/export/rtdose", file: "dose.dcm", label: "DICOM RT Dose" },
    sr: { path: "/api/export/sr", file: "qa_sr.dcm", label: "DICOM Structured Report" },
    report: { path: "/api/report", file: "report.pdf", label: "PDF report" }
  };

  function initExport() {
    $$("[data-export]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var spec = EXPORTS[btn.dataset.export];
        message("export", "info", "Preparing " + spec.label + "…");
        busy(btn, function () {
          return api(spec.path, exportForm(btn.dataset.export), true);
        }).then(function (blob) {
          download(blob, spec.file);
          message("export", "ok", spec.label + " downloaded as " + spec.file + ".");
        }).catch(function (e) { message("export", "error", e.message); });
      });
    });
  }

  /* ---------- tool · batch QA ---------- */

  function refreshBatch() {
    $("#batch-cal").textContent = state.calibration ? "Ready" : "None yet. Build or load one first.";
    var method = $("#method").value;
    var info = state.methodInfo[method] || {};
    $("#batch-method").textContent = (info.label || method) +
      (method === "smoothed" ? ", " + ($("#smoothing-mm").value || "1.0") + " mm" : "") +
      (state.solveLateral ? ", lateral corrected" : "");
    var plane = $("#ref-plane").value;
    $("#batch-ref").textContent = state.refDose
      ? state.refDose.name + " (" + (plane ? plane + " plane at " + ($("#ref-position").value || "?") + " mm" : "slice with the highest dose") +
        ($("#ref-align").value !== "" ? ", moved onto each film by up to " + $("#ref-align").value + " mm" : "") + ")"
      : state.reference ? state.reference.name : "None. Only the dose of each film is calculated.";
    $("#batch-criteria").textContent = criteriaText() + ", threshold " + numberAt("threshold") + " %, target " + $("#target-pass").value + " %";

    var running = state.batchRunning;
    $("#btn-batch").disabled = running || !(state.calibration && state.batch.length);
    $("#btn-batch-stop").hidden = !running;
    $("#btn-batch-clear").hidden = running || !state.batch.length;
    $("#batch-drop input").disabled = running;
    $("#btn-batch-csv").disabled = running || !state.batch.some(function (row) { return row.status === "done" || row.status === "failed"; });
  }

  function renderBatch() {
    var target = Number($("#target-pass").value);
    var body = $("#batch-table tbody");
    body.textContent = "";
    state.batch.forEach(function (row) {
      var r = row.result || {};
      var tr = document.createElement("tr");
      [row.file.name, fmt(r.max), fmt(r.mean)].forEach(function (v) {
        var td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      var pass = document.createElement("td");
      if (r.pass === undefined) {
        pass.textContent = "–";
      } else {
        var chip = document.createElement("span");
        chip.className = "chip " + (r.pass >= target ? "good" : "bad");
        chip.textContent = fmt(r.pass, 1) + " %";
        pass.appendChild(chip);
      }
      var notes = document.createElement("td");
      notes.className = "batch-notes";
      notes.textContent = { waiting: "Waiting", running: "Working…", done: "", failed: "Failed: " }[row.status] +
        (r.shift ? ["Reference moved " + fmt(r.shift.dx_mm, 1) + " mm in x and " + fmt(r.shift.dy_mm, 1) + " mm in y, and turned " + fmt(r.shift.angle_deg, 1) + "°."] : [])
          .concat(row.notes).join(" ");
      tr.appendChild(pass);
      tr.appendChild(notes);
      body.appendChild(tr);
    });
    $("#batch-result").hidden = !state.batch.length;
  }

  // One film: dose, then the reference on its grid, then gamma. Fills in `row`.
  function runBatchFilm(row, s) {
    row.status = "running";
    row.result = null;
    row.notes = [];
    renderBatch();
    var measured, pixel;
    return api("/api/solve", solveForm(row.file, s.solve)).then(function (res) {
      row.result = { max: res.max_dose_gy, mean: res.mean_dose_gy };
      row.notes = res.warnings || [];
      measured = b64ToBlob(res.dose_npy_b64);
      pixel = s.pixel || res.pixel_size_mm;
      if (res.dpi_assumed && !s.pixel && (s.plane || s.reference)) {
        row.notes = row.notes.concat("Pixel size " + fmt(pixel) + " mm is a guess, because the scan has no resolution in its TIFF. " +
          "The gamma result is not reliable: enter the pixel size and run again.");
      }
      if (!s.plane) { return s.reference; }
      return api("/api/reference", referenceForm(measured, pixel, s.plane)).then(function (ref) {
        row.notes = row.notes.concat(ref.warnings);
        if (ref.shift) { row.result.shift = ref.shift; }
        return b64ToBlob(ref.reference_npy_b64);
      });
    }).then(function (reference) {
      if (!reference) { return; }
      return api("/api/gamma", gammaForm(measured, reference, pixel, s.criteria, s.threshold)).then(function (res) {
        // No evaluated point is no result, not a 0 % pass rate.
        if (res.points_evaluated) { row.result.pass = res.pass_rate_pct; }
        row.notes = row.notes.concat(res.warnings || []);
      });
    }).then(function () {
      row.status = "done";
    }, function (e) {
      row.status = "failed";
      row.notes.push(e.message);
    });
  }

  function csvCell(value) {
    var text = String(value);
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }

  // The columns of `chromadose batch-qa`'s summary.csv, then the notes.
  function batchCsv() {
    var shifted = state.batch.some(function (row) { return row.result && row.result.shift; });
    var lines = [["film", "max_dose_Gy", "mean_dose_Gy", "gamma_pass_rate_pct"]
      .concat(shifted ? ["dx_mm", "dy_mm", "angle_deg"] : [], ["notes"])];
    state.batch.forEach(function (row) {
      if (row.status !== "done" && row.status !== "failed") { return; }
      var r = row.result || {};
      var sh = r.shift;
      lines.push([
        row.file.name.replace(/\.tiff?$/i, ""),
        r.max === undefined ? "" : r.max.toFixed(4),
        r.mean === undefined ? "" : r.mean.toFixed(4),
        r.pass === undefined ? "" : r.pass.toFixed(1)
      ].concat(
        !shifted ? [] : sh ? [sh.dx_mm.toFixed(2), sh.dy_mm.toFixed(2), sh.angle_deg.toFixed(2)] : ["", "", ""],
        [(row.status === "failed" ? "Failed: " : "") + row.notes.join(" ")]
      ));
    });
    return lines.map(function (cells) { return cells.map(csvCell).join(","); }).join("\n") + "\n";
  }

  function initBatch() {
    dropzone($("#batch-drop"), function (files) {
      if (state.batchRunning) { return; }
      files.forEach(function (f) { state.batch.push({ file: f, status: "waiting", result: null, notes: [] }); });
      renderBatch();
      refresh();
    });

    $("#btn-batch-clear").addEventListener("click", function () {
      state.batch = [];
      message("batch", "", "");
      renderBatch();
      refresh();
    });

    $("#btn-batch-stop").addEventListener("click", function () {
      state.batchStop = true;
      message("batch", "info", "Stopping after this film…");
    });

    $("#btn-batch-csv").addEventListener("click", function () {
      download(new Blob([batchCsv()], { type: "text/csv" }), "summary.csv");
    });

    $("#btn-batch").addEventListener("click", function () {
      var s;
      try {
        s = {
          solve: solveSettings(),
          plane: state.refDose ? planeSettings() : null,
          reference: state.refDose ? null : state.reference,
          pixel: $("#batch-pixel").value,
          criteria: criteriaText(),
          threshold: numberAt("threshold")
        };
      } catch (e) { message("batch", "error", e.message + " It is in step 3."); return; }

      var rows = state.batch.slice();
      rows.forEach(function (row) { row.status = "waiting"; row.result = null; row.notes = []; });
      state.batchRunning = true;
      state.batchStop = false;
      refresh();
      rows.reduce(function (before, row, i) {
        return before.then(function () {
          if (state.batchStop) { return; }
          message("batch", "info", "Film " + (i + 1) + " of " + rows.length + ": " + row.file.name);
          return runBatchFilm(row, s).then(renderBatch);
        });
      }, Promise.resolve()).then(function () {
        state.batchRunning = false;
        var failed = rows.filter(function (row) { return row.status === "failed"; }).length;
        var left = rows.filter(function (row) { return row.status === "waiting"; }).length;
        message("batch", failed ? "error" : left ? "info" : "ok",
          (rows.length - failed - left) + " of " + rows.length + " films done" +
          (failed ? ", " + failed + " failed" : "") + (left ? ", " + left + " not run" : "") + ".");
        refresh();
      });
    });
  }

  /* ---------- tool · RT plan geometry ---------- */

  function initPlan() {
    dropzone($("#plan-drop"), function (files) {
      state.planFile = files[0];
      fileLine("#plan-name", state.planFile.name);
      refresh();
    });

    $("#btn-plan").addEventListener("click", function () {
      var btn = this;
      var form = new FormData();
      form.append("rtplan", state.planFile, state.planFile.name);
      form.append("include_setup", $("#plan-setup").checked ? "true" : "false");
      message("plan", "info", "Reading plan…");
      busy(btn, function () { return api("/api/plan-geometry", form); }).then(function (res) {
        var body = $("#plan-table tbody");
        body.textContent = "";
        res.beams.forEach(function (b) {
          var tr = document.createElement("tr");
          [
            b.beam_number === null ? "–" : String(b.beam_number),
            b.beam_name || "–",
            fmt(b.gantry_angle, 1),
            fmt(b.collimator_angle, 1),
            fmt(b.couch_angle, 1),
            b.beam_energy_mv === null ? "–" : b.beam_energy_mv + " " + b.beam_energy_unit
          ].forEach(function (v) {
            var td = document.createElement("td");
            td.textContent = v;
            tr.appendChild(td);
          });
          body.appendChild(tr);
        });
        $("#plan-result").hidden = false;
        message("plan", res.beams.length ? "ok" : "info",
          res.beams.length ? res.beams.length + " beam(s) found." : "No treatment beams in this plan.");
      }).catch(function (e) { message("plan", "error", e.message); });
    });
  }

  /* ---------- boot ---------- */

  function init() {
    $$("[data-measured-line]").forEach(function (el) { el.dataset.empty = el.textContent; });

    $$(".steps button").forEach(function (b) {
      b.addEventListener("click", function () { navigate(b.dataset.step); });
    });
    $$("[data-goto]").forEach(function (b) {
      b.addEventListener("click", function () { navigate(b.dataset.goto); });
    });
    window.addEventListener("hashchange", function () { showStep(location.hash.slice(1)); });

    initCalibrate();
    initSolve();
    initCompare();
    initSync();
    initExport();
    initExportPlan();
    initBatch();
    initPlan();
    loadHealth();

    showStep(location.hash.slice(1));
  }

  init();
})();
