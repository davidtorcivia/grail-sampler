import { rubricate } from "./kit/illum.js?v=3";

const sheet = document.querySelector(".rubric-sheet");
if (sheet) {
  const opts = {
    style: "draft",
    draw: "read",
    rich: 0.55,
    cache: false,
    host: sheet,
    select: {
      initial: ".ini",
      drop: ".ini.drop",
      quote: "blockquote.draft-quote",
      figure: "figure.draft-fig",
      code: "pre.draft-code",
      pull: ".pull",
      aside: "aside.draft-note",
      nav: "nav.draft-toc",
      paraph: "p.par",
      filler: ".fill",
      break: "hr.draft-cut",
    },
  };

  let handle = null;
  let timer = 0;

  try {
    handle = rubricate(sheet, opts);
  } catch (err) {
    // Degrade silently if canvas/WebGL is unavailable.
  }

  window.redrawRubric = function (drawMode) {
    if (!handle) return;
    clearTimeout(timer);
    timer = setTimeout(function () {
      try {
        handle.redraw(drawMode ? { draw: drawMode } : {});
      } catch (err) {}
    }, 60);
  };

  window.addEventListener("grail:theme", function () {
    window.redrawRubric("still");
  });
}
