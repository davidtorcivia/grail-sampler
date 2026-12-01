(function () {
  var saved = localStorage.getItem("grail-theme");
  if (saved === "dark" || saved === "light") {
    document.documentElement.setAttribute("data-theme", saved);
  }

  window.toggleTheme = function () {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    var nxt = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", nxt);
    localStorage.setItem("grail-theme", nxt);
    var btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = nxt === "dark" ? "Light" : "Dark";
    window.dispatchEvent(new CustomEvent("grail:theme", { detail: nxt }));
  };

  document.addEventListener("DOMContentLoaded", function () {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    var btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = cur === "dark" ? "Light" : "Dark";

    // Attach copy buttons to every .code-wrap block automatically
    document.querySelectorAll(".code-wrap").forEach(function (wrap) {
      var pre = wrap.querySelector("pre");
      if (!pre || wrap.querySelector(".copy-btn")) return;
      var b = document.createElement("button");
      b.type = "button";
      b.className = "copy-btn";
      b.textContent = "Copy";
      b.addEventListener("click", function () {
        window.copyText(b, pre.textContent || "");
      });
      wrap.appendChild(b);
    });
  });

  window.copyText = function (btn, text) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      var old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(function () { btn.textContent = old; }, 1300);
    });
  };

  // Classic AI-tell pattern highlighter (pure DOM text-node splitting, zero innerHTML!)
  var TELL_RE = new RegExp(
    "\\b(" +
      "not merely|not just|not simply|testament to|catalyst for|liminality|" +
      "cathedral of|profound manifestation|fundamental shift|unparalleled precision|" +
      "glaring liabilities|suite of structural|enduring dominance|in various aspects of life|" +
      "serves as a catalyst|more than a technological leap|stripping away|stripped of the frantic|" +
      "crucially|furthermore|moreover|fickle beast|let's take a look at" +
    ")\\b",
    "gi"
  );

  function appendTextWithTells(parent, text, highlightTells) {
    if (!highlightTells) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    var last = 0;
    TELL_RE.lastIndex = 0;
    var m;
    while ((m = TELL_RE.exec(text)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      }
      var mk = document.createElement("mark");
      mk.className = "tell";
      mk.textContent = m[0];
      parent.appendChild(mk);
      last = m.index + m[0].length;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  window.renderProse = function (el, rawText, highlightTells) {
    el.textContent = "";
    var parts = String(rawText || "").split(/\n\n+/);
    parts.forEach(function (chunk) {
      var trimmed = chunk.trim();
      if (!trimmed) return;
      var p = document.createElement("p");
      appendTextWithTells(p, trimmed, !!highlightTells);
      el.appendChild(p);
    });
  };

  window.renderMetricsLine = function (el, metrics) {
    el.textContent = "";
    (metrics || []).forEach(function (m, idx) {
      if (idx > 0) el.appendChild(document.createTextNode("  |  "));
      if (m.good) {
        var st = document.createElement("strong");
        st.textContent = m.label + " " + m.val;
        el.appendChild(st);
      } else {
        el.appendChild(document.createTextNode(m.label + " " + m.val));
      }
    });
  };

  window.renderDeltaItems = function (el, baseMetrics, grailMetrics) {
    el.textContent = "";
    var baseMap = {};
    (baseMetrics || []).forEach(function (m) { baseMap[m.label] = m.val; });
    var wanted = ["Mesmer Human", "Desklib AI", "ModernBERT AI", "Stem Echo"];
    var shown = 0;
    wanted.forEach(function (lbl) {
      if (shown >= 3) return;
      var gm = (grailMetrics || []).find(function (m) { return m.label === lbl; });
      if (!gm || !baseMap[lbl] || baseMap[lbl] === gm.val) return;
      var chip = document.createElement("span");
      chip.className = "delta-chip";
      chip.appendChild(document.createTextNode(lbl + ": " + baseMap[lbl] + " \u2192 "));
      var st = document.createElement("strong");
      if (gm.good) st.className = "is-good";
      st.textContent = gm.val;
      chip.appendChild(st);
      el.appendChild(chip);
      shown++;
    });
  };
})();
