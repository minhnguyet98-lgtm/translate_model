const audio = element.querySelector("audio");
const caption = element.querySelector("[data-caption]");
const player = audio.parentElement;
let cues = [];
let availableUntil = 0;
let complete = false;
let waiting = false;

function updatePlayback() {
    if (!audio.hasAttribute("src")) return;
    if (!complete && audio.currentTime >= availableUntil) {
        if (!audio.paused) {
            waiting = true;
            audio.pause();
        }
        if (audio.currentTime > availableUntil) audio.currentTime = availableUntil;
    }
    const time = audio.currentTime * 1000;
    const cue = cues.findLast(({ start_ms, end_ms }) => start_ms <= time && time < end_ms);
    caption.textContent = cue?.translation || "";
}

for (const event of ["timeupdate", "seeking", "play"]) {
    audio.addEventListener(event, updatePlayback);
}

watch("value", () => {
    const update = props.value;
    if (!update) {
        cues = [];
        availableUntil = 0;
        complete = waiting = false;
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
        caption.textContent = "";
        player.hidden = true;
        return;
    }
    if (update.cues) cues.push(...update.cues);
    if (update.until_ms !== undefined) availableUntil = update.until_ms / 1000;
    complete = Boolean(update.complete);
    if (update.audio?.url) {
        audio.src = update.audio.url;
        player.hidden = false;
    }
    updatePlayback();
    if (waiting && (complete || audio.currentTime < availableUntil)) {
        waiting = false;
        audio.play().catch(() => {});
    }
});
