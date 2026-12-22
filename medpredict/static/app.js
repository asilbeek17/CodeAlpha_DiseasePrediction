const key = document.querySelector("main").dataset.disease;
const form = document.getElementById("form");
const message = document.getElementById("message");
const answer = document.getElementById("answer");
const diagnosis = document.getElementById("diagnosis");
const IDLE = message.textContent;

let actual = null;      // known diagnosis while an unedited dataset patient is shown

function showMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
  message.hidden = false;
  answer.hidden = true;
}

const percent = (value) => {
  if (value < 0.01) return "< 1%";
  if (value > 0.99) return "> 99%";
  return Math.round(value * 100) + "%";
};

function effectRow({ label, effect }, largest) {
  const row = document.createElement("li");
  row.innerHTML = '<span></span><div class="track"><div class="bar"></div></div><span class="value"></span>';
  row.firstChild.textContent = label;
  const bar = row.querySelector(".bar");
  const width = Math.abs(effect) / largest * 50;
  bar.style.width = width + "%";
  bar.style.marginLeft = (effect > 0 ? 50 : 50 - width) + "%";
  bar.style.background = effect > 0 ? "var(--raise)" : "var(--lower)";
  row.lastChild.textContent = (effect > 0 ? "+" : "−") + Math.abs(effect * 100).toFixed(0);
  return row;
}

function show(result) {
  const above = result.probability >= result.threshold;
  document.getElementById("probability").textContent = percent(result.probability);
  document.getElementById("fill").style.width = result.probability * 100 + "%";
  document.getElementById("mark").style.left = `calc(${result.threshold * 100}% - 1px)`;
  document.getElementById("verdict").textContent =
    `${above ? "Above" : "Below"} the screening threshold of ${percent(result.threshold)} (black line).`;

  const largest = Math.max(...result.effects.map((e) => Math.abs(e.effect)));
  document.getElementById("effects").replaceChildren(...result.effects.map((e) => effectRow(e, largest)));

  document.getElementById("no-effects").hidden = result.effects.length > 0;

  const notes = [...result.warnings];
  if (result.missing) notes.push(`${result.missing} empty field${result.missing > 1 ? "s were" : " was"} filled with typical values.`);
  document.getElementById("warnings").replaceChildren(...notes.map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));

  diagnosis.hidden = actual === null;
  diagnosis.textContent = `Actual diagnosis of this patient: ${actual ? "disease present" : "no disease"}. ` +
    "The model was trained with this patient included.";
  message.hidden = true;
  answer.hidden = false;
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("No answer from the server. Is app.py still running?");
  }
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? "The server could not handle this request.");
  return body;
}

async function estimate() {
  try {
    show(await request(`/api/${key}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    }));
  } catch (error) {
    showMessage(error.message, true);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  estimate();
});

form.addEventListener("input", () => { actual = null; });

form.addEventListener("reset", () => {
  actual = null;
  showMessage(IDLE);
});

document.getElementById("example").addEventListener("click", async () => {
  try {
    const patient = await request(`/api/${key}/example`);
    for (const [name, value] of Object.entries(patient.values)) form.elements[name].value = value ?? "";
    actual = patient.diagnosis;
    await estimate();
  } catch (error) {
    showMessage(error.message, true);
  }
});
