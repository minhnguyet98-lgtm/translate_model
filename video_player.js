const video = element.querySelector("video");
let source, buffer, streamUrl;
let generation = 0;
let pending = Promise.resolve();
let liveAvailable = true;
let started = false;

function releaseStream() {
    video.removeAttribute("src");
    video.load();
    if (streamUrl) URL.revokeObjectURL(streamUrl);
    source = buffer = streamUrl = undefined;
}

function resetVideo() {
    generation++;
    pending = Promise.resolve();
    liveAvailable = typeof MediaSource !== "undefined";
    started = false;
    releaseStream();
}

function once(target, success, failure = "error") {
    return new Promise((resolve, reject) => {
        const listeners = new AbortController();
        const options = { signal: listeners.signal };
        target.addEventListener(success, () => {
            listeners.abort();
            resolve();
        }, options);
        target.addEventListener(failure, () => {
            listeners.abort();
            reject(new Error("Không phát được đoạn video."));
        }, options);
    });
}

function codecFor(bytes) {
    const data = new Uint8Array(bytes);
    // The AVC configuration box records the profile, constraints and level.
    for (let i = 0; i + 7 < Math.min(data.length, 65536); i++) {
        if (data[i] === 97 && data[i+1] === 118 && data[i+2] === 99 && data[i+3] === 67 && data[i+4] === 1) {
            const codec = Array.from(data.subarray(i + 5, i + 8), b => b.toString(16).padStart(2, "0")).join("");
            return `video/mp4; codecs="avc1.${codec}, mp4a.40.2"`;
        }
    }
    throw new Error("Không đọc được định dạng của đoạn video.");
}

async function appendSegment(url, currentGeneration) {
    if (!liveAvailable) return;
    const response = await fetch(url);
    if (!response.ok) throw new Error("Không tải được đoạn video.");
    const bytes = await response.arrayBuffer();
    if (currentGeneration !== generation) return;

    if (!source) {
        const codec = codecFor(bytes);
        if (!MediaSource.isTypeSupported(codec)) {
            liveAvailable = false;
            return;
        }
        source = new MediaSource();
        const ready = once(source, "sourceopen", "sourceclose");
        streamUrl = URL.createObjectURL(source);
        video.src = streamUrl;
        await ready;
        if (currentGeneration !== generation) return;
        buffer = source.addSourceBuffer(codec);
        buffer.mode = "sequence";
    }
    buffer.appendBuffer(bytes);
    await once(buffer, "updateend");
    if (currentGeneration !== generation) return;
    if (!started) {
        started = true;
        // Browsers allow autoplay with audio muted. The player can unmute it.
        video.muted = true;
        video.play().catch(() => {});
    }
}

async function showFinishedVideo(url, currentGeneration) {
    const time = video.currentTime;
    const resume = !video.paused || video.ended || !started;
    releaseStream();
    const ready = once(video, "loadedmetadata");
    video.src = url;
    await ready;
    if (currentGeneration !== generation) return;
    video.currentTime = Math.min(time, video.duration || time);
    if (resume) video.play().catch(() => {});
}

watch("value", () => {
    const update = props.value;
    if (!update) {
        resetVideo();
        return;
    }
    const currentGeneration = generation;
    pending = pending.then(async () => {
        if (currentGeneration !== generation) return;
        if (update.segment?.url) await appendSegment(update.segment.url, currentGeneration);
        if (update.complete?.url) await showFinishedVideo(update.complete.url, currentGeneration);
    }).catch(error => {
        if (currentGeneration === generation) {
            liveAvailable = false;
            console.warn(error);
        }
    });
});
