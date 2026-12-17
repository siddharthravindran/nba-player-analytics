// Save image: a phone gets its share sheet, which can save or post the picture; a computer downloads it. Returns false if the visitor backed out.
async function saveCanvas(cv, name) {
  const blob = await new Promise(r => cv.toBlob(r, "image/png")), f = new File([blob], name, {type: "image/png"});
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare && navigator.canShare({files: [f]})) {
    try { await navigator.share({files: [f]}); return false; } catch (e) { if (e.name === "AbortError") return false; }
  }
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  return true;
}
async function saveButton(b, what, make) {           // make: returns [canvas, file name]
  const label = b.dataset.label || (b.dataset.label = b.textContent), say = m => { b.textContent = m; setTimeout(() => b.textContent = label, 2000); };
  if (window.goatcounter && goatcounter.count) goatcounter.count({path: "share/" + what + "-image", title: "share/" + what + "-image", event: true});
  try {
    await Promise.all(["700 40px Inter", "600 40px Inter", "400 40px Inter", '500 40px "JetBrains Mono"'].map(f => document.fonts.load(f, "Aņģćč$→▲")));
    if (await saveCanvas(...make())) say("Image saved");
  } catch (e) { say("Couldn’t make the image"); }
}
