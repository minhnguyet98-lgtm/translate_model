const status = element.querySelector("[data-status]");
const elapsed = element.querySelector("[data-seconds]");
const progress = element.querySelector("progress");
const panel = progress.parentElement;
let startedAt = null;
let timer;

function seconds() {
    return Math.floor((performance.now() - startedAt) / 1000);
}

watch("value", () => {
    const update = props.value;
    panel.hidden = !update;
    clearInterval(timer);
    if (!update) {
        startedAt = null;
        return;
    }

    startedAt ??= performance.now();
    progress.hidden = Boolean(update.done);
    status.textContent = update.label;
    if (update.done) {
        elapsed.textContent = `sau ${seconds()} giây`;
        startedAt = null;
        return;
    }

    if (update.total > 0) {
        progress.max = update.total;
        progress.value = update.completed;
    } else {
        progress.removeAttribute("value");
    }
    function showTime() {
        if (!panel.isConnected) {
            clearInterval(timer);
            return;
        }
        elapsed.textContent = `· Đã chạy ${seconds()} giây`;
    }
    showTime();
    timer = setInterval(showTime, 250);
});
